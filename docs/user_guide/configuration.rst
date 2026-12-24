Configuration Guide
===================

YAML, Python mappings, typed models, and parameter construction share one
strict resolver. Unknown fields are rejected, and the pre-v1 API does not keep
compatibility aliases for removed input shapes.

Complete document
-----------------

The top-level sections, as the input schema
(``RadioSimConfig.model_json_schema()``, emitted by
``tools/generate_reference.py``) declares them:

.. include:: ../generated/config_sections.rst.inc

``instrument`` owns exactly one source of antenna positions and identities.
Local formats also require explicit identity and geodetic location:

.. code-block:: yaml

   instrument:
     source:
       kind: layout_file
       path: ../antenna_layout_examples/hera_5.txt
       format: radiosim
       telescope_name: HERA
     location:
       longitude_deg: 21.4283
       latitude_deg: -30.72152
       height_m: 1051.69
     default_diameter_m: 14.0
     diameter_overrides: []

   baseline_selection:
     correlations: all
     length_filter: null
     azimuth_ranges_deg: []

   beams:
     mode: analytic
     model:
       kind: circular_aperture
       taper:
         kind: gaussian
         edge_taper_db: 10.0

   receptors:
     default:
       basis: linear
       feed_rotation_deg: 0.0
     overrides: []
     output_basis: auto

   jones:
     G:
       amplitude_error: 0.02

   obs_time:
     start_time: "2025-01-01T00:00:00"
     duration_seconds: 60.0
     time_step_seconds: 10.0
     exposure_rule: full_cadence

   obs_frequency:
     mode: explicit
     channel_frequencies_hz: [100000000.0, 101500000.0, 108000000.0]
     channel_widths_hz: [1000000.0, 1000000.0, 1000000.0]

   sky_model:
     sources:
       - kind: test_sources
         num_sources: 3
         seed: 7

   visibility:
     sky_representation: point_sources
     allow_lossy_point_rasterization: false

   execution:
     backend: numpy
     precision:
       preset: double
     simulator: rime
     offline: true
     sky_loading:
       max_workers: null
       executor: auto
     solver:
       workers: 1
       executor: thread

   workflow:
     output_dir: output
     result_filename: visibilities
     result_format: hdf5
     collision_policy: error
     save_results: false
     plot_results: false
     open_plots_in_browser: false
     plotting_backend: bokeh
     visibility_phase_unit: radians
     save_log: false

``instrument.location.height_m`` is a WGS84 *ellipsoidal* height in metres
(the height ``astropy.coordinates.EarthLocation.from_geodetic`` takes), not a
height above mean sea level. Zero and negative heights are valid: the geoid
lies up to about 106 m below the ellipsoid, so many coastal sites have a
negative ellipsoidal height, and a site below sea level is more negative
still (the Dead Sea shore lies about 430 m below sea level, an ellipsoidal
height near -410 m because the geoid there is about 20 m above the
ellipsoid). The accepted range is
``[-12000, 100000]`` m: the lower bound lies below the deepest point of the
solid Earth's surface (the Challenger Deep, about 10 935 m below sea level,
plus the most negative geoid undulation), and the upper bound is the Karman
line, which admits ground, airborne and stratospheric-balloon sites. NaN and
infinities are rejected. The same rule, from
:mod:`radiosim.utils.geodesy`, applies to the CLI's ``--height``, to heights
embedded in dataset and known-telescope sources, and to
``get_location_and_time``. The resolved location keeps the configured
longitude, latitude and height exactly (a longitude from 180 up is lowered by
360). A height read back from the geocentric coordinates of a dataset or a
registry entry is checked with a 1 micrometre allowance, because ``0.0`` comes
back from them as about ``-3e-10`` m at many sites.

``instrument.location.latitude_deg`` is a geodetic latitude in **decimal
degrees** in ``[-90, 90]``, and ``instrument.location.longitude_deg`` an
east-positive longitude in decimal degrees in ``[-180, 360)``. That interval is
the union of the two east-positive conventions, ``[-180, 180]`` and
``[0, 360)``; a value in ``[180, 360)`` is the same meridian as the value 360
lower and resolves to it (``338.5717`` and ``-21.4283`` are one site). Both
must be finite. A value outside its interval is rejected at validation, never
wrapped: no correctly written coordinate lies there, and wrapping is how a
mistyped longitude used to move the array to another meridian without an
error. The same rule, from :mod:`radiosim.utils.geodesy`, applies to the CLI's
``--latitude`` / ``--longitude``, to sites embedded in dataset and
known-telescope sources, to the observability plan and to
``get_location_and_time``.

RadioSim does not parse sexagesimal angles. Write ``longitude_deg: 21.4283``,
not ``21:25:42``: RadioSim reads its YAML without the YAML 1.1 base-60 number
form, so an unquoted ``21:25`` is text, which the numeric field rejects with a
message asking for decimal degrees (under plain YAML 1.1 it would silently be
the integer ``1285``). For the same reason a leading-zero integer such as
``010`` is not octal: write integers without leading zeros. Everything else --
signed decimals, ``1_000``, ``1.0e+8``, ``.inf``, ``yes``/``no``/``true``/
``false``, ``null`` and quoted strings -- reads exactly as in any YAML 1.1
loader. A float needs its decimal point (``1.0e+8``, not ``1e8``) to be a YAML
number.

See :doc:`instrument_resolution` for source formats, precedence, baseline
criteria, lifecycle, and output provenance.

Frequency modes
---------------

``obs_frequency`` is a discriminated union. ``mode: explicit`` accepts one or
more strictly increasing values in Hz. ``mode: grid`` accepts a start,
interval, inclusive bandwidth, and ``Hz``, ``kHz``, ``MHz``, or ``GHz`` unit.
The bandwidth-to-interval ratio must be integral; resolution preserves the
requested spacing.

Execution and workflow
----------------------

``execution`` selects the backend, complete precision policy, simulator,
global offline policy, and the two worker blocks below. ``workflow`` is CLI-only
post-run orchestration. ``ResolvedSimulationConfig`` excludes workflow state, and
Python constructors never save, plot, prompt, skip, log, or open a browser
implicitly.

``execution.backend`` is exactly ``numpy``, ``jax``, ``dask``, or ``auto``. See
:doc:`backends` for what each one executes, for ``auto``'s precedence, and for
the measured comparison between them.
``backend: dask`` also requires ``execution.dask.chunks`` (``whole_array`` or the
largest chunk in bytes), and ``execution.dask`` is refused with any other
backend; :doc:`backends` says why the choice has no default.
``backend: jax`` likewise requires ``execution.jax.device``: ``cpu``, ``gpu`` or
``tpu`` (strict; an absent device is refused at setup, never replaced) or
``runtime_default`` (the JAX runtime's own default device). ``execution.jax`` is
refused with any other backend, and with ``simulator: mmode`` only ``cpu`` is
accepted; see "The jax backend and its device" in :doc:`backends`.

Simulator selection
-------------------

``execution.simulator`` accepts exactly the keys of the simulator registry:
``rime``, the direct RIME summation and the default, and ``mmode``, the
m-mode full-sidereal harmonic forward model. There is no second
selector; a value the registry does not hold is a schema error naming the
registered set.

The m-mode block
----------------

``execution.mmode`` is **required** with ``simulator: mmode`` and **forbidden**
with ``simulator: rime``. An absent block never changes a direct run.

.. code-block:: yaml

   execution:
     simulator: mmode
     mmode:
       convention: radiosim.mmode-forward.v1
       frame_model: radiosim.frozen-cirs-rigid-era.v2
       harmonic_convention: radiosim.shaw-polarized-harmonics.v2
       lmax: 64
       mmax: 64
       quadrature_nside: 64
       working_memory_bytes: 1073741824
       deficit_tolerance: 0.01          # or recorded_only

The three convention fields are required exact literals, so a document cannot
select an unreviewed forward model, frame or harmonic convention by spelling a
different string. Integers are strict and booleans are not integers.
``radiosim.shaw-polarized-harmonics.v2`` expands ``Q_H + i U_H`` in the
harmonics the package labels spin ``-2``; the package's ``spin_ylm(s)`` is the
Goldberg et al. (1967) harmonic of spin ``-s``, so in the usual CMB labelling
this is the spin ``+2`` expansion, where ``Q + i U`` has spin ``+2``.
``radiosim.frozen-cirs-rigid-era.v2`` freezes the celestial frame at the middle
of the sidereal cycle and applies the site's diurnal aberration as a fixed map of
ground directions; the retired ``v1``, frozen at the first sample and without
diurnal aberration, is refused with that guidance.
``working_memory_bytes`` is a strict positive integer used only for
deterministic scheduling; it does not enter the scientific fingerprint. It sets
the largest block of channels and baselines the per-``m`` products are taken
over, and a budget below one block is refused at ``run()`` before any solver
work.

``deficit_tolerance`` is required. It is the largest difference from the direct
sum the gate accepts, as a fraction of the largest direct visibility (a number
above 0 and at most 1), or ``recorded_only`` to accept any difference and record
it. The difference is measured at every published cell against the
certificate's 128-node direct sum through the Astropy transforms, the sum
``rime`` evaluates when its own exposure average is resolved, so a pass means
every cell is within the tolerance of it. There is no default because the
honest answer depends on the sky: a sky that never sets is usually good to
``1e-3`` or better at ``lmax = 16``, and one with rising and setting sources to
several per cent (the measurements are :ref:`below <mmode-horizon-sources>`).
Either way ``result.solver.direct_gate`` records the difference
(``accuracy_bound_jy``), in the result files too.

Validation requires ``4 <= lmax <= 4088``, ``0 <= mmax <= lmax``,
``lmax <= 2 * quadrature_nside``, ``mmax < 2 * quadrature_nside``
(``mmode_quadrature_azimuth``), and a ``quadrature_nside`` that is a power of
two, at least 2. The transfer grid has ``4 * quadrature_nside`` equally spaced
azimuths, on which ``exp(+2i nside phi)`` and ``exp(-2i nside phi)`` are the
same function, so ``m = 2 * quadrature_nside`` cannot be told from its
negative; ``lmax = mmax = 16`` with ``quadrature_nside: 8`` is therefore
refused (use ``mmax: 15``, or ``quadrature_nside: 16``). The ``4`` floor is the smallest ``lmax`` for which the
gate's diagnostic levels ``lmax/4`` and ``lmax/2`` are distinct; an ``lmax`` outside
the range is rejected with ``mmode_truncation_check`` when the document is
validated.

``quadrature_nside`` names the resolution of both transfer grids, each of
``12 * nside**2`` nodes on ``3 * nside`` Gauss-Legendre rings with ``4 * nside``
uniform azimuths. The **iso-Gauss** grid covers the sphere, with its rings about
the celestial pole; it integrates the kernel without the horizon, which is
smooth. The **horizon grid** covers the half sphere above the horizon, with its
rings about the zenith; it integrates the kernel of sources that rise or set,
whose step to zero then lies at the edge of the grid rather than across its
rings.

Every run then derives its own validation grid without configuration knobs::

   lcheck = min(lmax + max(8, lmax // 8), 4096)
   mcheck = min(lcheck, mmax + max(8, max(1, mmax // 8)))
   qcheck = next_power_of_two(max(2 * quadrature_nside, lcheck // 2 + 1))

``lmax: 4096``, and every value above ``4088``, is a typed rejection rather than
a claim of convergence: the ceiling reserves at least eight further multipoles
inside the fixed transform ceiling so the omitted physical tail can be measured.

The full-sidereal time variant
------------------------------

``obs_time`` has two shapes. The untagged UTC interval is the only ``rime``
input:

.. code-block:: yaml

   obs_time:
     start_time: "2025-01-01T00:00:00"
     duration_seconds: 65.0
     time_step_seconds: 10.0
     exposure_rule: clip_last

``start_time`` is an ISO-8601 UTC calendar timestamp, ``YYYY-MM-DD``
optionally followed by ``Thh:mm``, ``:ss`` and any number of fractional
digits, with an optional ``Z`` or ``+hh:mm`` / ``-hh:mm`` offset (converted to
UTC). It is read exactly, digit for digit, and the result records it with every
fractional digit (at least three). Other spellings astropy accepts, such as
``2025:001:00:00:00`` or ``J2025.0``, are refused: write a year-day start as its
calendar date, ``2025-01-01T00:00:00``. ``start_time`` is the centre
of the first sample, so the observation interval is
``[start_time - time_step_seconds/2, start_time - time_step_seconds/2 +
duration_seconds)`` and holds ``ceil(duration_seconds / time_step_seconds)``
samples (a quotient within 32 ulp of an integer counts as that integer).
Sample ``k`` is centred ``k * time_step_seconds`` after ``start_time``.

``exposure_rule`` is required and decides the last sample when the duration is
not a whole number of cadences:

``full_cadence``
   Every sample is ``time_step_seconds`` wide. The example above gets seven
   10 s samples, 70 s of exposure, the last running 5 s past the interval.
``clip_last``
   The last sample ends at the end of the interval. In the example it is 5 s
   wide and centred on the middle of those 5 s, 57.5 s after ``start_time``;
   65 s of exposure in all.

The two give the same grid when the duration is a whole number of cadences. A
duration shorter than one cadence is refused under both rules: its only sample
would be centred before ``start_time``. Set ``time_step_seconds`` to the
duration instead. The
last sample's width is the ``integration_time`` every consumer uses: the Q
time-smearing term, the noise stage's ``tau``, and the integration time each
export writes. ``weights`` stay a sample count (1 per sample) under both rules;
a noisy UVFITS or Measurement Set export with ``weights_export:
inverse_variance`` follows the shorter ``tau``. A noiseless export has no
inverse-variance weights, so there the shorter exposure is only in the
integration time (``INTTIM``; ``EXPOSURE`` and ``INTERVAL``).

Each sample centre is the exact instant (the decimal start plus an exact
multiple of the binary cadence, through any leap second, on a TAI timeline)
rounded once to the nearest two-part Julian date, an integer ``jd1`` and a
``jd2`` in ``(-0.5, 0.5]``: at most 2.4e-12 s from the exact instant. The HDF5
result keeps that pair and the exact ``start_time`` spelling. The JSON summary's
``observation`` block has the exact start as ``start_time_iso_utc`` and the
first and last sample centres rounded to the nanosecond. UVFITS and Measurement
Set exports store the same instants as finely as the format allows. UVFITS holds
days since the first sample's UTC midnight, which resolves about 1e-11 s in a
``float64`` file and 2e-10 s in a ``float32`` one during the first day. A
Measurement Set's ``TIME`` is one float64 count of seconds and resolves 1e-6 s,
so a stored time is within 4.8e-7 s. ``read_uvfits`` and
``read_measurement_set`` return two-part Julian dates read from the file;
pyuvdata's own ``UVData.time_array`` is a one-part Julian date and rounds the
same file's times by up to 2.0e-5 s.

Every sample centre must lie inside the pinned offline IERS Earth-orientation
table; one outside it is rejected during resolution with issue code
``iers_range``. See :doc:`earth_orientation`.

The m-mode solver takes the distinct strict variant instead:

.. code-block:: yaml

   obs_time:
     mode: full_sidereal
     start_time: "2025-01-01T00:00:00"
     sidereal_samples: 257
     integration_fraction: 1.0

This ``start_time`` must be a whole number of milliseconds; a finer one is
refused with issue code ``mmode_start_time_resolution``. The solver anchors its
celestial frame at the millisecond while the Earth Rotation Angle grid uses
every digit, so a finer start would put the two up to 0.5 ms (3.6e-8 rad of
Earth rotation) apart. Round the start to the millisecond yourself, or use
``rime``. Trailing zeros do not matter: ``.1230`` is accepted.

``sidereal_samples`` is a strict positive integer. ``integration_fraction`` is a
strict finite float in ``(0, 1]`` that scales the exposure top hat without
removing a sample. No duration, UTC cadence, explicit time list, flag or window
weight is accepted in this variant: the sample centres are a complete,
unflagged, uniformly spaced Earth Rotation Angle cycle with no duplicated
endpoint, and the whole grid -- centres, exposure edges and cycle boundaries --
is built in exact rational arithmetic before any value is rounded to a
binary64 radian view. UTC is an output and provenance coordinate here, not the
coordinate that owns the topology.

Earth orientation is read from exactly one bundled offline table -- the same
one the ``rime`` solver uses (:doc:`earth_orientation`). There is no
network lookup, no implicit table selection, and no automatic download, so a
grid whose mapped cycle leaves that table is rejected rather than silently
extrapolated.

m-mode rejection contract
-------------------------

The cross-field rules below tie a document to one solver. They are semantic
errors -- ``ConfigSemanticError``, not schema errors -- because each field is
legal on its own and is rejected only under the solver named. The table is
generated from the code by ``tools/generate_reference.py``, and the message is
the exact text of the rejection:

.. include:: ../generated/solver_config_rules.rst.inc

Every rule in the table fails during config validation, before backend
allocation, output-path creation, or any harmonic work.

The public m-mode scope is point, Gaussian, HEALPix and hybrid skies; every
point spectrum the ``rime`` solver evaluates (power law, piecewise power law,
sampled per-channel Stokes tables, log-polynomial and ordinary-polynomial
``spectral_coeffs``, with optional validity bounds and a rotation measure, Q, U
and V scaled with Stokes I, held fixed in Jy on rows marked
``fixed_polarization_mask``, or read from an independent polarization table),
through the ``rime`` point solver's own steps; scalar beams (aperture-physics
blockages, support legs and Zernike surfaces included) and full-efield beams
(the analytic ``short_dipole`` and BeamFITS under ``uvbeam_peak_common_v1``),
each with ``beams.pointing`` offsets and, for scalar beams, ``beams.squint``;
every ``receptors.frame``; and every Jones term that is fixed to the antennas or
to the ground over the run (:ref:`the table below <mmode-jones-scope>`).

A HEALPix map enters as the pixel-measure sky the ``rime`` HEALPix solver
integrates: each stored pixel is a delta function at its centre carrying its
flux density, converted per channel from kelvin with the pixel solid angle
(the model's ``brightness_conversion`` for Stokes I, Rayleigh-Jeans for Q, U
and V; under ``planck`` every Stokes-I pixel of every channel must be finite
and above zero kelvin). RING, NEST and sparse maps give the same ledger,
ordered by RING index; a pixel whose Stokes values are zero at every channel
contributes nothing and is left out of the ledger, though it still counts in
``component_element_counts``. Q and U are carried from the map's ``icrs`` or
``galactic`` basis into the frozen ``CIRS(t0)`` basis, as for point sources.
A hybrid sky adds the point and pixel coefficients before the transfer
product. For a map, the frame certificate and the truncation gate treat the
pixels as they treat point sources: tier 1c compares the horizon-free
harmonic cube with the horizon-free direct sum over the same pixel centres,
so it measures how well ``lmax`` resolves the kernel (beam times fringe) at
those centres, not how smooth the map is, and the map's own ``nside`` is not
bound by ``lmax``; ``mmode_quadrature`` (``lmax <= 2 * quadrature_nside``)
concerns the transfer grids only. On the three-antenna fixture (baselines of 3.4
to 4 m, 2.5 m dishes, 50 and 60 MHz, ``ludwig3``) at ``lmax = 16``,
``mmax = 15``, ``quadrature_nside = 8``, maps that are zero north of declination
-62 deg (scalar, and polarized in Galactic coordinates) passed and differed from
``rime``, averaged over each exposure, by 1.8e-4 of the run's largest visibility
at map ``nside = 4`` and by 3.4e-5 and 7.3e-5 at map ``nside = 8``.
A full-sky map (scalar, map ``nside = 4``, 192 pixels, ``quadrature_nside`` equal
to ``lmax``) passes the frame certificate. Its pixels that rise and set carry the
horizon's step: at ``lmax = 16`` the gate refused it with a difference of 0.114
from the direct cube, and at ``lmax = 32`` with 81 samples it passed with 0.068.

The following payload checks raise ``UnsupportedConfigError`` at ``run()``
rather than at config time:

.. include:: ../generated/mmode_run_rules.rst.inc

A Gaussian is too extended when its
quadrature cloud would reach beyond the tangent plane's hemisphere or would
need more than ``GAUSSIAN_CLOUD_MAX_ORDER`` (64) nodes per axis.

At ``run()`` these checks run after setup has resolved the instrument, loaded
the beams and the sky, and allocated the backend, but before the frame
certificate or any harmonic work. ``radiosim validate`` (through
``Simulator.preflight()``) applies the same rule set to what the document and
the files its ``jones:`` section names decide -- a Jones term that moves, or
``beams.model.offset_reflector`` --
and reports those before any sky is read. The source-shape rules and the
elevation conditions of ``T`` and ``Z`` need the loaded sky, so only a run decides them. Use ``rime`` for the unsupported inputs other than a malformed shape,
which needs correcting. The two source-shape rules are checked by
``MModeSimulator.solve()``, not by the solver itself, so they guard
``Simulator.run()`` only.

.. _mmode-frozen-frame:

**The frozen frame.** The harmonic solution needs a sky that turns rigidly about
one axis, so ``radiosim.frozen-cirs-rigid-era.v1`` transforms every source once,
to the geocentric CIRS frame of ``start_time``, and from there moves it only by
the Earth Rotation Angle. Annual aberration, precession-nutation, light
deflection by the Sun and polar motion keep their ``start_time`` values for the
whole cycle, and diurnal aberration (at most 0.32 arcsec, at the equator) is left
out. ``rime`` evaluates all of them at every sample. The m-mode source directions
are therefore off by a fraction of an arcsecond. Over 576 frames the largest error
in one cycle was between 0.37 and 0.78 arcsec (1.8e-6 to 3.8e-6 rad), depending on
the site, the date and the start hour. The frames start at 00:00, 06:00, 12:00 and
18:00 UTC on the 15th of each month of 2022 to 2025, at three sites (latitude,
longitude, height: -30.72 deg, 21.43 deg, 1073 m; 0 deg, 0 deg, 0 m; 52.9 deg,
6.87 deg, 20 m). Each error is the largest over 20000 directions, uniform on the
sphere, at 13 phases a twelfth of a cycle apart, above the horizon and more than
5 deg from the Sun.

Within about 1 deg of the Sun the error is larger, because the Sun moves about 1 deg
a day and the light deflection it causes moves with it. In the same frames, with 20000
directions within 10 deg of the Sun's mid-cycle position, the largest errors by the
smallest distance from the Sun's centre at the 13 phases were:

=================== ==============
Distance from Sun   Largest error
=================== ==============
0.27 to 0.5 deg     1.9 arcsec
0.5 to 1 deg        1.0 arcsec
1 to 2 deg          0.62 arcsec
2 to 5 deg          0.47 arcsec
=================== ==============

A source nearer than 0.27 deg is behind the solar disk, where the deflection
formula no longer describes anything that can be seen.

The frame certificate measures what this does to each run, before any harmonic
work, and refuses the run (``MModeFrameCertificateFailed``) past fixed limits.
There is no setting that relaxes them. Two of the limits bound the size of the
error:

* the fringe phase may differ between the frozen and the astropy directions by at
  most 5e-3 rad, over every baseline, channel, source and quadrature direction;
* the two direct-sum cubes, with their horizon error bounds added, may differ by
  at most ``5e-5 * max(1 Jy, V) + 1e-10 Jy``, ``V`` being the largest visibility
  of the astropy one (its own error bound included), and by at most 5e-5 in the
  L2 norm relative to the larger of the astropy cube's norm and 1 Jy per cell.

The cube limit is the one that restricts the array. The error grows with the
baseline in wavelengths, and in one example it crossed the limit between 3.3 and 5
wavelengths. The example is one East-West baseline at latitude -30.7 deg, longitude
21.4 deg and 1000 m, at 50 MHz, with a start at 2025-01-01T00:00:00 and 49 samples,
2.5 m dishes, two unpolarized circumpolar sources (2 Jy at RA 60, Dec -75 deg; 1 Jy
at RA 200, Dec -62 deg) and the cross-correlation only:

======== =========== =============== ============== =================
Baseline Wavelengths Cube difference Limit          Frame certificate
======== =========== =============== ============== =================
4 m      0.67        8.6e-6 Jy       5.9e-5 Jy      passes
14.6 m   2.4         2.9e-5 Jy       5.9e-5 Jy      passes
20 m     3.3         4.2e-5 Jy       5.8e-5 Jy      passes
30 m     5.0         5.9e-5 Jy       5.7e-5 Jy      refused
60 m     10          9.9e-5 Jy       5.4e-5 Jy      refused
======== =========== =============== ============== =================

The last column is the frame certificate's decision alone. A run that passes it can
still be refused by the truncation gate described below.

Because of the 1 Jy floor the limit is not relative for a faint sky: the 60 m case
with every flux times 0.01 passes the certificate, with a difference of 9.2e-5 of
its largest visibility. Use ``rime`` for longer baselines, or where an error of this size
matters.

.. _mmode-jones-scope:

**Jones terms, squint and pointing offsets.** The transfer function of a baseline
is its response at one instant; turning the sky by an angle ``a`` multiplies the
order-``m`` part by ``exp(i m a)`` only if nothing but the sky moves. So each
kind of ``jones:`` block is taken or refused by whether it stays fixed to the
antennas or to the ground over the sidereal day:

.. list-table::
   :header-rows: 1
   :widths: 34 14 52

   * - Block
     - m-mode
     - Why
   * - ``G``: errors, elevation curve, ``scatter``, a ``table`` without a time axis
     - taken
     - Constant. The boresight does not track, so the elevation curve is a number.
   * - ``G``: a ``linear_drift`` or ``sinusoidal`` ``time_model`` (array-wide or
       per antenna), ``fluctuation``, a ``table`` with a time axis
     - refused
     - ``mmode_static_gain``; the first two at config time, the table at setup.
   * - ``B``, ``Rc``, ``Kd``, ``X``, ``D``: every kind, with their ``scatter``
     - taken
     - Constant in time; evaluated per channel.
   * - ``M``: every kind
     - taken
     - One factor per baseline and product.
   * - ``Q``: ``bandwidth_smearing``
     - taken
     - A function of direction and channel.
   * - ``Q``: ``time_smearing``
     - refused
     - ``mmode_time_smearing``: the exposure average is already exact.
   * - ``T``: every delay, opacity and mapping function
     - taken
     - Fixed to the ground. Refused with ``mmode_troposphere_horizon`` when a
       source reaches the horizon, where the mapping diverges, and by the gate on a
       sky too low for the run's ``lmax`` (:ref:`measured <mmode-low-troposphere>`). Niell's
       hydrostatic function has an annual term: the kernel takes it at the first
       sample, and the frame certificate compares that with each exposure's date.
   * - ``Z``: ``constant`` and ``gradient`` ``tec``, ``faraday``, and
       ``faraday_from_tec`` with a ``fixed`` ``field_epoch``
     - taken
     - Fixed to the ground.
   * - ``Z``: any ``drift``
     - refused
     - ``mmode_ionosphere_drift``.
   * - ``Z``: ``faraday_from_tec`` with ``field_epoch`` ``observation_time``
     - refused
     - ``mmode_ionosphere_field_epoch``: the field is read at each sample's date.
   * - ``Z``: ``ionex``
     - taken only if constant
     - ``mmode_ionosphere_ionex`` unless every map of the file is the same and
       ``time_interpolation`` is ``nearest`` or ``linear``.
   * - ``Z``: ``turbulent`` without a drift
     - taken
     - Its uniform background takes the harmonic path and its fluctuation is
       integrated along each source's track; see below.

``T``, ``Z``, squint and pointing offsets are defined above the horizon, and the
harmonic expansion needs them over the whole sphere. The cube reads the kernel
only where a source is, so below the lowest elevation any visible source reaches
the solver continues the kernel smoothly, and leaves it exactly unchanged above.
For ``Z`` and a displaced beam it folds the direction back up. ``T`` depends on the
elevation alone, so there it continues the mapping ``1 / sin(el)`` itself, with a
join whose order grows with ``lmax``. The consequences:

* These runs need more room than plain ones. On the three-antenna fixture
  (baselines of 3.4 to 4 m, 2.5 m dishes, 50 and 60 MHz, two polarized sources
  that stay above 35 degrees, ``ludwig3``, ``lmax = 16``, ``mmax = 15``, 49
  samples) the gate refused ``T`` (both mapping functions), ``Z`` (a gradient with
  a rotation measure; a field-derived one at 0.3 TECU), a 3 degree squint, a 4
  degree tilt, both together and a tilted short dipole at
  ``quadrature_nside = 8``, on tier 1a. At ``quadrature_nside = 16`` it passed all
  of them, and at 50 MHz all ten terms with squint and tilt in one run. ``G``, ``B``, ``Rc``, ``Kd``, ``X``, ``D``, ``M`` and
  ``Q`` alone add nothing to expand and passed at 8.
* The lower the sky, the larger the ``lmax`` and ``quadrature_nside`` that ``T``
  needs; the table below has the measured limits.
* A tilted beam must stay above its own horizon down to the fold's lowest
  elevation, ``asin(0.21 sin(el))`` for a lowest source elevation ``el``: 6.9
  degrees for 35. A 10 degree tilt on the same sky was refused by tier 1a, although
  ``rime`` is right there.

.. _mmode-low-troposphere:

**How low a sky** ``T`` **takes.** A common delay cancels between two antennas, so
what the harmonic sum has to expand is mostly the opacity, ``exp(-tau / sin(el))``.
The gate's answers for two polarized sources at latitude -50, the second one's
lowest elevation above the first's, on the same antennas at 50 MHz with 0.05 neper
of zenith opacity and ``quadrature_nside = 32``. The percentages of the largest
visibility are the recorded deficit of complete runs, which was the difference from
``rime`` to 3e-6; an answer without one is tiers 1a and 1c alone:

.. list-table::
   :header-rows: 1
   :widths: 24 19 19 19 19

   * - Lowest source
     - ``lmax = 16``
     - ``lmax = 24``
     - ``lmax = 32``
     - ``lmax = 40`` / ``48``
   * - 22.5 deg, ``simple`` / ``niell``
     - passed, 0.065 / 0.070 %
     - passed (``nside`` 16 too)
     - passed
     - not run
   * - 20 deg, ``simple`` / ``niell``
     - refused by tier 1c
     - passed, 0.010 / 0.009 %
     - passed, 0.001 / 0.003 %
     - not run
   * - 17.5 deg, ``simple`` / ``niell``
     - refused by tier 1c
     - passed, 0.015 % / refused by tier 1c
     - passed / refused by tier 1c
     - not run
   * - 15 deg, ``simple``
     - not run
     - refused by tier 1c, 0.047 %
     - not run
     - passed at 40, 0.004 %
   * - 12.5 deg, ``simple``
     - not run
     - not run
     - refused by tiers 1a and 1c, 0.027 %
     - refused at 48 by tier 1c, 0.004 %

Below 20 degrees a larger ``lmax`` is needed, and the gate decides each run;
``T`` stays a harmonic term there. At 12.5 degrees (``simple``, 145 samples,
``quadrature_nside = 32``) ``lmax`` 56 and 63 passed, with 3.59e-5 and 1.66e-5
of the largest visibility from ``rime``. More modes are not always better:
``lmax`` 64 at ``quadrature_nside = 64`` was refused by the frame certificate
(a horizon root off by 2.004e-5 rad against its 2e-5 limit), and ``lmax`` 96, the
closest to ``rime`` of these, fails tier 1c's tail factor (2.42 against 5).
Only ``simple`` and one layout were run at 12.5 degrees; ``niell`` and lower
elevations were not.

With ``quadrature_nside = 16`` tier 1a refuses 20 degrees at ``lmax`` 24. The
refusals at 15 and 12.5 degrees are of runs that were close to ``rime``: the gate
also asks the residual to fall by a factor of 5 or more to ``lcheck``, and there it
fell by 2.9 to 5.5. An opacity of 0.2 neper passed at 20 degrees and ``lmax`` 24
(0.036 %). A refusal of a run with ``T`` names its lowest elevation. ``rime`` has no
such limit.

The passing runs above 35 degrees, and the run without any of these, differed from
``rime``, averaged over each exposure, by 4.9e-4 to 9.0e-4 of the run's largest
visibility, which is the recorded deficit to 1e-6. It is mostly the ``ludwig3``
window described below. At ``lmax = 32`` with the horizon left out, where that has
converged, those terms were within 2.4e-6 to 2.8e-6 of ``rime``, and the tilted dipole within 2.7e-6 at
``lmax = 48``, against 2.5e-6, the frozen-frame error, for the same fixture without
them. Constant IONEX maps converge more
slowly because their interpolation has kinks at the map's grid lines. An ITU-R
P.676 opacity was not measured.

.. _mmode-turbulent-screen:

**A static turbulent screen.** A ``turbulent`` ``tec`` has structure down to 1 m on
the shell, about 1e-6 rad seen from the ground, so no transfer grid samples it and
no ``lmax`` expands it. Nor can its phase be moved onto the sky: the screen is fixed
to the ground and a source moves through it, so each source sees a different phase
at every instant. The solver splits the kernel exactly into that of the screen's
uniform background column, which takes the harmonic path like a ``constant``
``tec``, and the rest. The rest is needed only along each source's own track, where
it is a function of one variable whose fastest wavelength is the screen's 1 m, and
the solver integrates it there over every exposure with Gauss-Legendre panels
short enough to follow that wavelength. Nothing is band-limited and nothing is
left out. This part is a direct sum, not a harmonic one: for it, ``mmode`` does what
``rime`` would do with some 1e5 samples per exposure.

* **What checks it.** The frame certificate integrates the same tracks, frozen and
  operational, with 64- and 128-node rules on different panels and refuses a run
  in which they differ by more than its 1e-11 limit. Tier 2 measures the complete
  published cube against the 128-node sums; tiers 1a and 1c judge the harmonic
  path, so they see the background column. No limit changed.
* **What limits it.** The frozen frame is off by up to 1.1e-6 rad over the day,
  some tenths of a metre to a metre on the shell, as large as the screen's
  smallest structure. The certificate bounds the result and refuses a screen that
  is too strong. On the fixture above at 50 MHz (``lmax = 16``, 49 samples) 0.1
  TECU rms at 10 km passed with 7.8e-5 Jy of a limit of 7.9e-5, and 0.2 TECU, with one
  source 10 degrees from the pole, was refused with 1.7e-4 of 5.4e-5. The error
  grows with the screen's strength and falls with frequency: at 150 MHz 0.1 TECU
  took 1.4e-5 of 5.0e-5.
* **What it costs.** The nodes are proportional to the distance the pierce point
  covers: 7.6e4 for each exposure and rule on average, for two sources 8 and 15
  degrees from the pole, each node evaluated over every Fourier mode of the
  screen. There are two rules and two frames. The integral took 10 minutes on an
  M1 Max with ``execution.solver.workers: 6``, where the whole solve of a
  ``constant`` column takes 20 seconds besides its certificate's horizon scan. A
  source that rises and sets costs more, because its pierce point moves fastest at
  the horizon: one at Dec 0, with 0.02 TECU rms, took 33 minutes, and passed with
  the deficit of the same run without the fluctuation (0.18).
  The workers share this integral and change no bit of it. Use few sources.

On that run the fluctuation moved the cube by 7.7e-3 of the largest visibility, and
the recorded deficit was 3.257e-4, against 3.255e-4 with the uniform column alone.
One exposure of a source 1.5 degrees from the pole agreed with ``rime``, averaged
with 160 panels of 48 nodes, to 6e-6 of the fluctuation on ``rime``'s own
directions. An average of ``rime`` over a few samples per exposure does not resolve
the screen and is not a reference for it.

A source that goes below a term's own ``minimum_elevation_deg`` is refused with
the message ``rime`` gives. ``rime`` looks at its sample instants; m-mode
integrates each exposure, so it judges the source's lowest elevation in the day.

**Receptor frames and full-efield beams.** As under ``rime``, a polarized run
(or one whose antennas the frame would not rotate alike) must name
``receptors.frame``; an omitted frame is rejected after the sky loads
(``ReceptorFrameRequiredError``). The m-mode kernel states the coherency in the
frozen ``CIRS(t0)`` North/East pair of each direction. Receptors that follow the
sky (``celestial``, ``equatorial`` mounts) are constant there; receptors fixed to
the ground -- a scalar beam under ``az_za`` or ``ludwig3`` (the ``rime`` solver's
own frame term), or a full-efield beam -- are carried into it by the angle
between the frozen CIRS pole and the site's geodetic pole at each direction.
On the frame floor that leaves, see the measurements below.

.. _mmode-horizon-sources:

**Sources near and across the horizon.** The sky of a solve is a sum of delta
functions (points, Gaussian quadrature nodes, pixels), so the cube reads the
kernel only where a source goes, and each source falls into one of three kinds:

* One that stays above the horizon all day never meets the horizon factor. It
  takes the transfer without the horizon's step, which is smooth, so its harmonic
  sum converges fast however close it comes to the horizon. A beam is continued
  below the horizon by ``abs(alt)``, where no such source sees it.
* One that rises and sets takes the transfer with the step. A step is not
  band-limited, so its harmonic sum converges slowly, and the cube differs from
  the direct sum mostly in the exposures near its rising and setting.
* One that never rises contributes exactly zero and is left out of the sum.

Measured with one unpolarized 1.1 Jy source under the short dipole (the fixture
above at latitude -30.7 deg, 50 MHz, ``quadrature_nside`` 16 and 32 for ``lmax``
16 and 32; the circumpolar limit is Dec -59.3 deg), the difference from the
certificate's direct cube as a fraction of the largest visibility, and the answer
of gate ``v5`` (which required the difference to halve from ``lmax/4`` to
``lmax``; gate ``v6`` passes a run when the difference is within
``deficit_tolerance``):

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Declination (deg)
     - ``lmax = 16``, 49 samples
     - ``lmax = 32``, 81 samples
   * - -61, -60, -59.5 (never set; lowest 1.7, 0.7 and 0.2 deg up)
     - 1.5e-8, passed
     - 1e-14 (-60), passed
   * - -59.2, -59, -58, -56
     - 0.40 to 0.48, refused by tier 2
     - 0.47 (-59), 0.34 (-56), refused
   * - -50
     - 0.24, refused by tier 2
     - 0.17, passed
   * - -40 to 40
     - 0.13 to 0.23, passed
     - 0.05 to 0.11 (-30, 0, 20, 40), passed
   * - 50
     - 0.26, passed
     - not run
   * - 55 to 59
     - 0.37 to 0.48, refused by tier 2
     - 0.34 (56), refused

So a source that crosses the horizon is supported, with the accuracy the table
shows; a track that runs beside the horizon for hours keeps almost half its
largest visibility unresolved at these ``lmax``. The difference falls slowly and
not always monotonically with ``lmax``: with a source at Dec +45 it was 0.231 at
``lmax = 16``, 0.174 at 24 and 0.214 at 32 (Dec -40: 0.148, 0.130, 0.157). Gate
``v5`` passed the first and refused the second of those Dec +45 runs; ``v6``
compares each with your tolerance, so the more accurate run is never the one
refused. Set ``deficit_tolerance`` to what your use allows; a run that needs a
rising sky to better than a few per cent needs ``rime``. The frame certificate
passed in all 30 of these runs and in the 21 made with the scalar beam under
``ludwig3``. Its root error was at most 6.9e-6 rad (limit 2e-5) and its cube
difference at most 3.0e-5 Jy (limit 5e-5 Jy), both at the most grazing track.

The frozen frame itself leaves the aberration, precession and nutation of half a
day: at most 1.1e-6 rad in direction over the day (3.0e-6 rad before ``v2``), and
2e-6 to 3e-6 of the largest visibility on these 4 m baselines at 50 MHz. It grows
with baseline length in wavelengths.

.. _mmode-singular-bases:

**What converges.** No unit receptor frame is regular on the whole sphere, and
the harmonic sum converges only as fast as the kernel is smooth. ``ludwig3`` about
the zenith is regular over the visible sky, and so are the short dipole and a
smooth full-efield beam. ``celestial`` is singular at the celestial poles and
``az_za`` at the zenith, the beam's peak; a polarized kernel with such a point in
it converges about as ``l**-2`` at every source, however far away. The solver
therefore multiplies the response by a window that falls to zero at the singular
point and is exactly 1 from the closest distance any visible source comes to it.
The cube is unchanged, and the kernel is smooth. Stokes I and V of two antennas
with the same kind of frame are regular without a window and take none.

How large an ``lmax`` this needs depends on that closest distance. On the fixture
above with two polarized sources (4 m baselines, 50 MHz, scalar beam,
``quadrature_nside`` 32, or 16 for ``az_za`` up to ``lmax`` 32), tier 1c's residual
as a fraction of the largest visibility and tier 1c's answer under its ``v5``
rule were:

.. list-table::
   :header-rows: 1
   :widths: 34 16 17 17 16

   * - Frame, closest source
     - ``lmax = 24``
     - ``lmax = 32``
     - ``lmax = 40``
     - ``lmax = 48``
   * - ``az_za``, 31 deg from the zenith
     - 3.7e-4, passed
     - 5.8e-6, passed
     - 6.7e-7, passed
     - 8.6e-8, passed
   * - ``celestial``, 22 deg from the pole
     - 1.6e-3, refused
     - 3.7e-4, passed
     - 1.6e-5, refused
     - 4.1e-6, passed
   * - ``celestial``, 15 deg from the pole
     - 6.1e-3, refused
     - 3.3e-3, refused
     - 7.8e-4, refused
     - 2.9e-4, passed

At ``lmax = 16`` all three were refused, with residuals of 4.4e-3 to 8.0e-3. The
residual of a windowed kernel falls unevenly, so the ``v5`` rule could refuse a
run on its tail factor alone, as the second row's was at ``lmax = 40`` (3.8
against a floor of 5) though it was the more accurate. Under gate ``v6`` tier 1c
is recorded and the residual reaches the decision through tier 2's measured
difference, which includes it. ``celestial`` needs the larger quadrature: with
its closest source at 22 degrees it failed tier 1a at ``lmax`` 32 with
``quadrature_nside`` 16, which under ``v6`` is recorded and decides nothing. A source within about 0.1 degrees of the singular point
leaves no window, and the run keeps the ``l**-2`` convergence: its accuracy bound
falls slowly with ``lmax``, and tier 2 refuses it wherever the bound is above your
``deficit_tolerance``.
``ludwig3`` or a full-efield beam has no such limit and is the better choice where
the frame is free.

For ``ludwig3`` the horizon-free transfer carries a window of its own, which is 1
on the visible sky and vanishes at the antipode of the boresight, where Ludwig's
frame is singular; it joins 1 at the horizon with seven continuous derivatives.
It costs a residual of 2.2e-4 to 2.9e-4 of the largest visibility on this fixture
at ``lmax = 16``, which falls about 7000 times by ``lmax = 24``.

**What the gate measures and refuses.** Tier 1a compares two quadratures of the
same truncated harmonic sum without the horizon, and tier 1b two quadratures of
the production cube, so a kernel that converges slowly in ``l`` passes both.
Tier 1c measures the convergence itself: the horizon-free cube on the ``qcheck`` quadrature, at
``lmax`` and at the reserved ``lcheck``, against the exact horizon-free direct sum
over the same directions and exposures (Gauss-Legendre in time, 128 nodes per
exposure, with the 64-node difference added as its own bound). Its ``v5`` rule passes a
residual at ``lmax`` of at most ``1e-8`` of the largest horizon-free direct
visibility ``V``, or one of at most ``1e-3 * V`` that falls from ``lmax`` to
``lcheck`` by at least ``max((lcheck / lmax)**6, 5)``. Both limits are
fractions of ``V`` with no absolute floor, so a sky scaled by any factor gets the
same decision. The residual bound matters where the fringe and the beam are not
yet resolved at ``lmax``: there the smooth part of the kernel falls fast whatever
its size and would carry the factor over the floor on its own.

Tier 2 measures the published cube against the certificate's direct sums at
every cell, frozen frame and operational, each with its root-enclosure error,
and passes when the operational one (``accuracy_bound_jy``) is within
``deficit_tolerance`` of the largest direct visibility. The differences at
``lmax/4`` and ``lmax/2`` are recorded as a diagnostic and decide nothing. Tiers 1a, 1b and 1c
are recorded and printed and decide nothing either: everything they can see also shows in tier 2's per-cell difference,
and their fixed limits are not monotone in the published cube's error. A pass
therefore certifies one thing, stated in the record: every cell of the noiseless
cube is within ``accuracy_bound_jy`` of the direct sum, and that is within your
tolerance (a ``noise:`` section adds its noise after the gate). The refusal is ``MModeTruncationGateFailed``; its message leads with
the bound, the tolerance and the reference, and names ``lmax``, every residual
and limit. A run the gate refuses publishes nothing.

**Gaussian sources.** A Gaussian is the ``rime`` solver's elliptical Gaussian
written on the sphere through the orthographic coordinates ``(l, m)`` of its
ICRS tangent plane, with flux element ``S G(l, m) dl dm`` and its linear
polarization carried to every point by parallel transport from the centre. The
solver integrates it as a product Gauss-Hermite cloud whose order per axis
bounds the relative error of ``exp(i k x)`` by ``2**-60``, with ``k`` the larger
of ``lmax + 1`` and ``2 pi (max |b| + max D) / lambda_min``. Beam, fringe,
``w`` term and receptor frame are evaluated at every cloud point, so this is
the sphere-exact integral of the model. ``rime`` integrates the same model under
``visibility.gaussian_source_model: sphere_exact``; under ``flat_envelope`` it
applies the flat Fourier envelope at the source centre, and the two solvers then
differ for an extended source by the variation of the beam and the ``w`` term
across it.

Worker policy
-------------

Loader concurrency and solver concurrency are separate policies with separate
failure modes, so they are separate blocks. Neither is a single global
``n_workers``; the removed ``execution.n_workers`` field is rejected with a
message naming both replacements.

.. code-block:: yaml

   execution:
     sky_loading:
       max_workers: null   # null => auto: min(requested loads, cpu_count, 8)
       executor: auto      # auto | thread | process
     solver:
       workers: 1          # clamped to the number of time samples
       executor: thread    # the only supported value

``sky_loading`` governs how many sky models are loaded concurrently.
``executor: auto`` uses processes when the loader arguments can be pickled and
falls back to threads when they cannot; ``thread`` forces threads; ``process``
demands processes and fails loudly if the arguments cannot cross the boundary.
Global offline policy is installed in every worker, so an offline run cannot
reach the network from inside one. Offline, ``diffuse_sky`` and ``pysm3``
sources read their data files from astropy's download cache, record that in the
provenance notes, and raise ``CachedDataUnavailableError`` for a file that is
not there; catalogue sources are refused.

``solver.workers`` parallelizes the **time axis only**: each worker computes a
contiguous block of time samples and the blocks are reassembled in time order,
so every ``workers`` value produces a bit-identical result. The pre-clamp
request is recorded even when the clamp lowers it. ``executor: process`` is
rejected — the solver closure holds beam handlers and astropy objects that
cannot cross a process boundary.

Both resolved values reach ``result.resolved_config``, and therefore
``provenance_sha256``, the HDF5 ``resolved_config_json``, and the summary JSON.

Rejections, verbatim:

.. code-block:: text

   execution.n_workers: not a field; use execution.sky_loading.max_workers for
   sky-loader concurrency or execution.solver.workers for solver concurrency.

   execution.sky_loading.max_workers must be a positive integer or null (null
   means auto).

   execution.solver.workers must be a positive integer.

   execution.solver.executor=process: unsupported; the solver closure holds beam
   handlers and astropy objects that cannot cross a process boundary. Use
   execution.solver.executor=thread.

Sky representation and the ``hybrid`` mode
------------------------------------------

``visibility.sky_representation`` is ``point_sources``, ``healpix_map``, or
``hybrid``. ``hybrid`` solves a point component and a HEALPix component on one
shared instrument, beam system, receptor set, time grid, and backend, then sums
them: ``V_total = V_point + V_healpix``. It is not an approximation and not a
conversion — neither payload is materialized into the other.

.. code-block:: yaml

   visibility:
     sky_representation: hybrid
     healpix_pixel_measure: catalogue_flux
     pixel_sum_accuracy: 0.01

The ``sky_model`` section must then contribute both kinds of payload — at least
one source that resolves to point sources and at least one that resolves to a
HEALPix map. ``configs/hybrid_sky_example.yaml`` is a complete, offline,
runnable document that does exactly that. The result records which components it
solved, their element counts, and a separate timing for each, in
``result.solver`` and ``result.performance``.

``pixel_sum_accuracy`` is required with ``healpix_map`` and ``hybrid`` and has no
default. It is the largest error of the sum over the map's pixels you accept, as a
fraction of the autocorrelation, from 0.001 to 0.1. RadioSim works out the NSIDE
that target needs and warns when the map is coarser. It changes neither the NSIDE
nor a visibility. The advice for equal circular dishes:

.. list-table::
   :header-rows: 1

   * - ``pixel_sum_accuracy``
     - Any array, at least
     - Autocorrelation, 14 wavelength dishes
     - 80 wavelength baseline, same dishes
   * - 0.1
     - NSIDE 4
     - 64
     - 256
   * - 0.01
     - 64
     - 128
     - 256
   * - 0.001
     - 512
     - 512
     - 512

:doc:`beam_models` ("HEALPix sampling advice") gives the rule and what it leaves
out. A document without the field is refused:

.. code-block:: text

   visibility.pixel_sum_accuracy: is required (no default) with
   visibility.sky_representation='healpix_map'. It is the largest acceptable error
   of the sum over HEALPix pixels, as a fraction of the autocorrelation, from 0.001
   to 0.1. ...

``point_sources`` sums no pixels, so the field is refused there. It is required
under ``mmode`` as under ``rime``.

``allow_lossy_point_rasterization`` (default ``false``) gates the one remaining
lossy path: rasterizing point sources into a HEALPix grid, which quantizes
positions to pixel centers.

Three runtime rejections replace conversions that used to happen silently. Each
is raised before any beam load, backend allocation, or output path is created:

.. code-block:: text

   visibility.sky_representation=hybrid requires a sky model with both a
   point-source payload and a HEALPix payload; the resolved model carries only
   {formats}. Request point_sources or healpix_map, or add a source of the missing
   kind.

   visibility.sky_representation=point_sources would discard the HEALPix payload
   carried by the resolved sky model. Request hybrid to sum both components, or set
   visibility.allow_lossy_point_materialization=true to convert the HEALPix payload
   to point sources.

   visibility.sky_representation=healpix_map would rasterize {n} point source(s)
   into the HEALPix grid, which quantizes positions to pixel centers. Request
   hybrid to sum both components, or set
   visibility.allow_lossy_point_rasterization=true to opt in.

``visibility`` has no ``calculation_type`` field. It was removed before v1.0:
it validated two values and no module read either of them. The solver strategy
is selected by ``execution.simulator``, whose accepted values are exactly the
keys of the simulator registry — ``rime`` and ``mmode``. A document
that still sets ``visibility.calculation_type`` is rejected with removed-field
guidance; see :doc:`../migration_guide`.

What a pixel keeps when it moves (``visibility.healpix_pixel_measure``)
-----------------------------------------------------------------------

The direct-sum solver evaluates every HEALPix pixel at the apparent direction of
its centre, which aberration and light deflection displace from the catalogue
direction by up to about 20 arcseconds. Aberration also changes solid angle: it
crowds the sky towards the direction the observer moves in. What the map means
then has two legitimate readings, so a ``rime`` document with a HEALPix component
(``healpix_map`` or ``hybrid``) must name one. There is no default.

``catalogue_flux``
   The map is a set of fluxes attached to the pixel centres. A pixel of
   brightness ``T`` has the flux of ``T Omega_pix``, with the catalogue pixel area
   ``Omega_pix = 4 pi / N_pix`` at every time, and only its direction moves.

``apparent_brightness``
   The map is a brightness field. A pixel keeps ``T`` and covers the area
   ``J Omega_pix`` in the apparent frame, so its flux is that of
   ``T J Omega_pix``. ``J`` is the Jacobian determinant of the same
   pressure-zero transform that moves the centre, taken at the centre at each
   sample and applied to Stokes I, Q, U and V alike.

For an observer moving at ``beta`` (in units of the speed of light) and a
catalogue direction ``n``,

.. math::

   J = \frac{1 - k}{\gamma^2 (1 + \hat n \cdot \vec\beta)^2},

where ``k = 2 G M_sun / (c^2 r)``, about 2e-8, is the first-order effect of light
deflection. The solver differentiates the transform exactly rather than using
this formula; the two differ by second-order deflection close to the Sun. ``J``
departs from one by up to ``2 |beta|``, about 2.1e-4, and the aberration factor
averages to one over the sphere, so the choice moves flux across the sky at the
1e-4 level and creates none.

An isotropic map shows the difference. Under ``apparent_brightness`` it stays
isotropic at every epoch. Under ``catalogue_flux`` it is brighter by
``2 n.beta`` towards the direction of motion, which follows the Earth's orbit
through the year.

Neither reading changes the brightness itself: the Doppler shift of the sky's
spectrum, also of order ``beta``, is not modelled.

``execution.simulator: mmode`` keeps the catalogue pixel area. It requires the
field as ``rime`` does (``healpix_pixel_measure_required``), accepts
``catalogue_flux`` and refuses ``apparent_brightness``
(``healpix_pixel_measure_mmode``). A ``point_sources`` document must leave the
field out (``healpix_pixel_measure_unused``). The stated value is written to the
result's resolved configuration.

Gaussian sources (``visibility.gaussian_source_model``)
-------------------------------------------------------

Required at setup when the point catalogue of a ``rime`` run has a Gaussian
source, with no default:

``flat_envelope``
   The point visibility times the Fourier transform of the Gaussian on its
   tangent plane, with the Jones response of the centre.

``sphere_exact``
   The integral over the sphere, with the fringe and its ``w`` term, the Jones
   chain and the horizon evaluated at every node of a quadrature.

:doc:`sky_models` gives the definition, the error bound, the cost and the limits.
A catalogue without Gaussian sources does not need the field, a
``healpix_map`` document must leave it out (``gaussian_source_model_unused``),
and ``mmode`` refuses ``flat_envelope`` (``gaussian_source_model_mmode``). The
stated value is written to the result's resolved configuration.

Phase centre (``visibility.phase_center``)
------------------------------------------

Without ``visibility.phase_center`` the direct-sum solvers phase to the fixed
local zenith (zenith drift), exactly as before the block existed:
``K = exp(-2 pi i (u l + v m + w (n - 1)))`` with ``(u, v, w)`` the ENU baseline
in wavelengths. ``kind: zenith_drift`` says the same thing in words. It is
dropped from the configuration dump and the resolved echo just as an absent
block is, so it gives the same result, the same ``scientific_sha256`` and the
same ``provenance_sha256``.

``kind: tracked`` phases every sample to a fixed right ascension and
declination:

.. code-block:: yaml

   visibility:
     phase_center:
       kind: tracked
       frame: icrs          # or fk5, which then also needs equinox
       ra_deg: 30.0
       dec_deg: -35.0
       name: FIELD-A        # the catalogue name written to UVFITS and MS

Every field is required; ``equinox`` (a Julian epoch such as ``J2000.0``) is
required for ``fk5`` and refused for ``icrs``. Which frame the coordinate is
meant in has two legitimate readings, so it is never defaulted.

What it means, exactly:

* The coordinate is held fixed. Its direction ``s0(t)`` at each sample centre is
  that coordinate carried through the same pressure-zero Astropy transform, at
  the same site and under the same pinned Earth-orientation table, as every sky
  source. A source at the centre's ICRS coordinate therefore has
  ``s - s0 = 0`` exactly, and its visibility is real and constant.
* The geometric phase becomes ``exp(-2 pi i b.(s - s0(t)) / lambda)``, with
  ``b`` the ENU baseline ``x_q - x_p``; ``Q`` measures its residual delay and
  fringe rate from ``s0(t)`` (see :doc:`jones_terms`).
* Nothing else moves. The beam still points where the mount points (the zenith,
  or a static ``beams.pointing`` offset), every direction-dependent term sees
  the same directions, and ``G``'s elevation curve still uses the pointing
  elevation. A tracked phase centre is a correlator choice, not a tracking
  telescope; a pointing that follows the sky is not modelled.
* The result records the centre (``result.phase_center``, a
  ``TrackedPhaseCenter``) and the solver convention
  ``radiosim.rime-tracked-phase-center.v1``. UVFITS and Measurement Set exports
  declare one sidereal catalogue entry in the stated frame, with ``cat_epoch``
  2000.0 for ``icrs`` and the equinox's Julian epoch for ``fk5`` (1950.0 for
  ``J1950.0``), and their ``uvw`` follow pyuvdata's projected frame: ``w``
  toward the apparent centre, ``v`` toward the declared frame's north. The
  file's centre is the solver's own ``s0(t)``, so the stored visibilities are
  the conjugated solver cube with no further phase. A
  Measurement Set can state ``fk5`` only at ``J2000.0`` (casacore's ``J2000``
  reference; its ``B1950`` is FK4), so its export refuses an ``fk5`` centre at
  any other equinox before writing anything; UVFITS writes it.
* ``execution.simulator: mmode`` refuses a tracked centre at the config stage
  (issue ``mmode_phase_center``): its frozen-frame transfer is stationary only
  for the fixed zenith.

Apparent-of-date coordinates (a "fixed apparent RA/Dec") are not offered: no
pyuvdata phase frame can label them, so a file could not state what it holds.

.. _output-and-result-formats:

Output and result formats
-------------------------

``result_format`` accepts exactly ``hdf5``, ``summary_json``, ``ms``, or
``uvfits``. HDF5 is complete; summary JSON is metadata-only.

HDF5, Measurement Set and UVFITS store ``complex64`` or ``complex128``
visibilities. ``execution.precision.output: float128`` (the ``extended``
preset) gives a ``complex256`` result, so a run that saves it in one of those
three formats is refused before it is solved, by ``radiosim validate``, by
config mode and by ``Simulator.check_result_format``, with
``UnrepresentableResultDtypeError`` naming ``summary_json`` as the format that
accepts it. To keep the visibilities, set ``output`` to ``float64`` or
``float32``.

An HDF5 file (schema ``8.0.0``) stores the per-sample UTC centres and
integration widths once, as the ``coordinates/time`` datasets, so its size
grows with the number of samples only through datasets. Up to schema
``5.0.0`` the same arrays were repeated inside the resolved configuration
string, and a run of about 30,000 samples could not be saved. The layout is
described in ``docs/api/io.rst``.

``run_subdir`` names the run directory under ``output_dir``. It is one path
component; omitted or ``null`` derives a name from the telescope, the first
and last channel frequency, the channel count, the start time and the duration.
``result_filename`` is the artifact's name without an extension (default
``visibilities``).

``radiosim simulate`` writes one artifact instead. Without ``--output`` it is
``visibilities`` with the extension of ``--format``: ``.h5``, ``.summary.json``,
``.ms`` or ``.uvfits``. A given ``--output`` must carry that extension (it is
appended to a name that has none), and the HDF5, MS and UVFITS names may hold no
other dot.

These refusals come before the simulation starts, from ``radiosim simulate`` and
``radiosim --config``, with exit status 1: an extension that does not match the
format, an existing target, a directory that is not writable, a missing
dependency, and a UVFITS result of a run that breaks a rule listed below.
``radiosim validate`` reports the last two for the ``workflow`` section; it does
not look at the output directory. UVFITS needs:

- channels that are evenly spaced, of equal width, with the width equal to the
  spacing (one channel is always accepted);
- antennas numbered 0 to 16777216, any number of them (pyuvdata stores the
  numbers as single-precision values, exact up to ``2**24``), with names of at
  most 8 ASCII characters that hold no ``!`` or BEL (pyuvdata's UVFITS reader
  deletes both);
- an ASCII telescope name.

The antenna table stores a dish diameter in single precision, so a diameter that
is not exact there is rounded: 14.6 m is written, and read back, as
14.600000381469727 m. A Measurement Set keeps it in double precision.

A run that breaks one of these rules can be saved as HDF5 or a Measurement Set
instead.

.. _export-pol-convention:

A Measurement Set or UVFITS export always states one choice,
``export_pol_convention``: ``sum`` or ``avg``. It is
``workflow.export_pol_convention`` in a configuration,
``--export-pol-convention`` for ``radiosim simulate`` and ``radiosim --config``
(the command line replaces the document's value), and the
``export_pol_convention`` argument of ``Simulator.check_result_format``,
``Simulator.save``, ``write_measurement_set`` and ``write_uvfits``. It has no
default: a missing choice is refused by name before the run, and the choice is
refused for HDF5 and summary JSON.

RadioSim computes with the coherency
``B = (1/2) [[I+Q, U+iV], [U-iV, I-Q]]``, so its visibilities satisfy
``XX + YY = I``. pyuvdata calls this the ``sum`` convention. The in-memory
result, HDF5, summary JSON and the ``UVData`` object of
``project_simulation_result`` hold it. That object declares it
(``pol_convention="sum"``), and so does a native HDF5 file, through the root
attribute ``pol_convention = "sum"`` (added in schema ``5.0.0``), and so does the
in-memory result (``SimulationResult.pol_convention``). CASA forms Stokes I
as ``(XX + YY) / 2``, the ``avg`` convention, and so reads half the flux of a
``sum`` file:

- ``sum`` stores the visibilities as computed: ``I = XX + YY``.
- ``avg`` stores every correlation multiplied by exactly 2:
  ``I = (XX + YY) / 2``, and the same factor for Q, U and V. Multiplying by 2
  adds no rounding. An ``avg`` export is refused if a doubled value would
  overflow the stored type, which needs a magnitude above half its largest
  value (about 1.7e38 for ``float32``).

Without a ``noise:`` section only the visibilities are scaled. The weights
(``nsample``; the Measurement Set ``WEIGHT`` and ``SIGMA`` columns) are written
the same way under both choices. In the run below every one was 1. That run
adds no noise, so they carry no flux units. With a ``noise:`` section the noise
sigma doubles under ``avg`` like the visibilities, and ``noise.weights_export``
decides whether the weights are a sample count or ``1/sigma_part^2``, with
``sigma_part`` the sigma of one real or imaginary part; see
:ref:`thermal-noise-declarations`.

The file declares the choice through pyuvdata's ``pol_convention``. In UVFITS
it is the primary-header keyword ``POLCONV``; in a Measurement Set it is the
main-table keyword ``pyuvdata_polconv``. The HISTORY holds a line starting
``export_pol_convention=``, and the projection record holds the field
``export_pol_convention``. RadioSim's readers refuse a file whose flag is
missing, is not ``sum`` or ``avg``, or differs from its record. They divide an
``avg`` file by 2 again, so a file read back holds the ``sum`` convention
whichever choice wrote it. For the run below, the ``sum`` and ``avg`` files of
each format read back byte-identical.

Measured with one 2 Jy source (Q = 0.6, U = 0.4, V = -0.2 Jy) on the phase
centre and three antennas, at the first time sample:

- CASA 6.7.6's own Stokes I (the ``ms`` tool with polarization selection
  ``I``) was 0.5 of the source's I from a ``sum`` file and 1.0 from an
  ``avg`` file. This held for the Measurement Set and for the ``float32``
  UVFITS file after ``importuvfits``.
- The Measurement Set result did not follow its ``pyuvdata_polconv`` keyword:
  it was 0.5 with the keyword set to ``sum``.
- ``importuvfits`` did not carry ``POLCONV`` into the Measurement Set it made.

So a file meant for CASA needs ``avg``. pyuvdata reads the flag back as
``pol_convention``. pyuvsim, matvis and fftvis compute in the ``sum``
convention, so comparing with them needs ``sum``.

.. _export-feed-metadata:

Feed angles, mounts and the linear label order
""""""""""""""""""""""""""""""""""""""""""""""

A Measurement Set or UVFITS export of **linear** feeds also states
``export_feed_label_order``: ``x_east`` or ``x_north``. It is
``workflow.export_feed_label_order`` in a configuration,
``--export-feed-label-order`` for ``radiosim simulate`` and ``radiosim
--config``, and the ``export_feed_label_order`` argument of
``Simulator.check_result_format``, ``Simulator.save``,
``write_measurement_set``, ``write_uvfits`` and ``project_simulation_result``.
It has no default: it is refused by name before the run when missing for
linear feeds, and refused for circular feeds (whose ``R`` and ``L`` it cannot
relabel) and for HDF5 and summary JSON.

- ``x_east`` writes the feed RadioSim calls X (feed angle ``pi/2 + r``, east
  when the feed rotation ``r`` is 0) as the file's ``x``: the order of
  RadioSim's results, pyuvdata and pyuvsim, and of every file written before
  the choice existed.
- ``x_north`` writes the feed RadioSim calls Y (feed angle ``r``, north when
  unrotated) as the file's ``x``: the stored ``XX`` is RadioSim's ``YY``, ``XY``
  its ``YX``, and the two feed angles of every antenna swap. This is the IAU
  order CASA uses. With ``avg`` (above) a CASA user gets I, Q, U and V
  directly.

The HISTORY holds a line ``export_feed_label_order=...`` and the projection
record the field ``export_feed_label_order``. RadioSim's readers refuse a
linear file whose record has no order (every linear file written before this
change), or whose feed angles do not put ``x`` a quarter turn east (``x_east``)
or west (``x_north``) of ``y``; they undo ``x_north``, so
``StandardVisibilityData.visibilities`` always hold RadioSim's ``x_east``
labels and ``StandardVisibilityData.export_feed_label_order`` names the file's
order. The scientific fingerprint does not depend on the order.

Every antenna's feed angles and mount type are written as pyuvdata
``Telescope.feed_angle`` and ``Telescope.mount_type``: the Measurement Set
``FEED`` table's ``RECEPTOR_ANGLE`` and ``ANTENNA`` table's ``MOUNT``, and the
UVFITS antenna table's ``POLAA``/``POLAB`` and ``MNTSTA``. The angles are those
of the output-basis feeds, ``(pi/2 + r, r)`` for linear and ``(r, r)`` for
circular, with ``r`` the antenna's ``feed_rotation_deg`` (a native circular
receptor reported in ``linear_xy`` keeps its rotation). The mount type is the
pyuvdata convention under which those angles describe the receptors the solver
simulated, so it follows ``receptors.frame`` as well as the antenna's mount:

.. list-table::
   :header-rows: 1

   * - Antenna
     - Written ``mount_type``
     - pyuvdata's reading of the feed angle
   * - unspecified mount (a local layout that states none)
     - ``other``
     - none: pyuvdata's value for unknown optics; it holds feed angles, which
       an empty mount field cannot (pyuvdata keeps both or neither)
   * - ``equatorial`` mount, any frame
     - ``equatorial``
     - from apparent celestial north
   * - full-efield beam (fixed mount)
     - ``fixed``
     - from north on the ground
   * - no frame named (the result cannot depend on it)
     - the antenna's mount
     - the mount's own convention
   * - ``celestial``
     - ``equatorial``
     - from apparent celestial north
   * - ``az_za``, ``fixed`` or ``alt-az`` mount
     - ``alt-az``
     - from each direction's vertical circle (parallactic angle)
   * - ``az_za``, Nasmyth mount
     - ``alt-az+nasmyth-r`` / ``-l``
     - parallactic angle plus / minus elevation
   * - ``ludwig3``, ``fixed`` mount
     - ``fixed``
     - from north on the ground, Ludwig-3 about the zenith
   * - ``ludwig3``, ``alt-az`` or Nasmyth dish parked at the zenith
     - ``fixed``
     - as above, with ``r`` plus ``parked_feed_angle_deg`` and, for Nasmyth
       right / left, plus / minus 90 degrees (the elevation of the zenith)

Measured for one Stokes-Q point source 20 degrees from the zenith (azimuth 60
degrees) with feed rotation 10 degrees: the X-feed position angle read from an
autocorrelation agrees with the angle pyuvdata's convention gives the written
feed angle (Astropy geometry, no RadioSim code) within 2.97e-9 rad in all
twelve cases measured (``celestial`` on fixed, alt-az and equatorial mounts;
``az_za`` on equatorial, fixed, alt-az and both Nasmyth mounts; ``ludwig3`` on
a fixed mount and on alt-az and both Nasmyth dishes parked at the zenith), and
is at least 0.137 rad off under every other convention. Apparent north is taken
as Astropy's ``HADec``; its ``CIRS`` north differs from it by 1.7e-6 rad at
that source (polar motion). The writers before this change wrote ``fixed`` and
``(pi/2, 0)`` for every antenna, which, read as ``fixed``, missed the simulated
X feed by up to 1.22 rad in the same cases and ignored the feed rotation.

One case is refused rather than written wrongly, and one is written with a
warning. Both are decided by the instrument, the receptors and the beam
assignments alone, so they are decided before the run (by
``Simulator.check_result_format``, which ``simulate`` and config mode call)
as well as by ``save``. ``radiosim validate`` applies them to an instrument it
resolves, but it reads no data: for a dataset layout (``uvfits`` or
``measurement_set``), whose mounts are in the file, it lists them
under "Not checked" as read at setup (as it does for a ``known_telescope``
with ``registry_policy: allow_network``), and they run only when the run
starts. The other layout files record no mount: an antenna there has the mount
``instrument.mount_type`` or ``instrument.mount_overrides`` states, and
``validate`` applies both rules to it, or an unspecified one, which neither rule
concerns; a ``known_telescope`` entry may carry mounts
(pyuvdata's offline HERA entry gives ``fixed``), and ``validate`` resolves it
and applies both.

- ``ludwig3`` with a pointing offset that moves the boresight off the zenith:
  feeds co-polar about another boresight match neither ``fixed`` nor
  ``alt-az``, so Measurement Set and UVFITS refuse it.
- UVFITS and ``fixed``: pyuvdata writes ``MNTSTA`` 7 and reads it back as
  ``fixed`` with the written feed angles, but CASA 6.7.6 ``importuvfits``
  reads it as ``ALT-AZ+BWG-L`` (a beam-waveguide alt-az dish; it read 6,
  pyuvdata's ``phased``, as ``ALT-AZ+BWG-R``), and AIPS defines no such code.
  A UVFITS export of an antenna written ``fixed`` is written, with one
  ``radiosim.io.standard_visibility.UvfitsFixedMountWarning`` per export
  (from ``check_result_format`` when it ran for the run, otherwise from the
  writer). For CASA, write a Measurement Set, which records ``fixed``. CASA
  read codes 0, 1, 4, 5 and 8 as ``ALT-AZ``, ``EQUATORIAL``,
  ``ALT-AZ+NASMYTH-R``, ``ALT-AZ+NASMYTH-L`` and ``BIZARRE``.

An instrument loaded from a pyuvdata file reads ``other`` as an unspecified
mount, so a RadioSim file read back as an instrument keeps its antennas'
unspecified mounts. HDF5 needs no new field: it already holds every antenna's
mount (instrument snapshot), feed rotation and native feed angles
(``receptors/``), and the frame and parked angles (resolved configuration).

A UVFITS export also states two choices where they matter. Each is refused by
name before the run when it is required and missing, and each is refused for
any other result format. They are ``workflow.uvfits_antenna_numbers`` and
``workflow.uvfits_precision`` in a configuration, ``--uvfits-antenna-numbers``
and ``--uvfits-precision`` for ``radiosim simulate`` and ``radiosim --config``
(the command line replaces the document's value), and the
``uvfits_antenna_numbers`` and ``uvfits_precision`` arguments of
``Simulator.check_result_format``, ``Simulator.save`` and ``write_uvfits``:

- ``uvfits_antenna_numbers``: ``keep`` writes the antenna numbers as they are;
  ``add_one`` writes every number plus 1. Required when the numbers include
  0: CASA 6.7.6 ``importuvfits``
  failed on every UVFITS file holding antenna number 0 that was tried
  (``SSMIndex::getIndex - access to non-existing row 18446744073709551615 in
  column DISH_DIAMETER``; layouts of 12, 6 and 4 antennas numbered from 0, and
  an ``mwa_metafits`` source with the ``correlator_input`` numbering), and
  imported the same files numbered from 1. ``add_one`` keeps each name,
  position and baseline with its antenna. Whenever the choice is recorded
  (it was required, or it is ``add_one``), the file's HISTORY holds
  ``uvfits_antenna_numbers=...`` and ``antenna_number_offset=0`` or ``1``,
  and the projection record holds ``antenna_number_offset``. RadioSim's reader
  subtracts the offset again; another reader sees the file's numbers. A
  Measurement Set needs no such choice: CASA reads it directly, and CASA
  6.7.6 read RadioSim Measurement Sets numbered from 0 (6 antennas; telescope
  names VLA, EVLA, MeerKAT and HERA) with ``listobs``, ``msmetadata``,
  ``flagdata``, ``split`` and ``tclean``. CASA's own conversion of such an MS
  to UVFITS depends on the telescope name: ``exportuvfits`` wrote stations 1
  to 6 for MeerKAT and HERA, and ``importuvfits`` read that file back, but it
  wrote stations 0 to 5 for VLA and EVLA, and ``importuvfits`` then failed on
  its own file with the error above.
- ``uvfits_precision``: ``float32`` or ``float64``, the width the visibilities
  are stored in. Required when the output precision is ``float64`` (the
  ``double`` preset, and ``radiosim simulate``'s default), because CASA
  6.7.6 ``importuvfits`` refuses a ``BITPIX -64`` file ("this class handles
  only FLOAT, SHORT, LONG and BYTE data"). ``float32`` rounds each real and
  imaginary part once to the nearest binary32 value; see
  :doc:`configuration_support` for its size. A single-precision result is
  stored in ``float32`` unless ``float64`` is given, which widens it without
  loss. Whenever the precision is stated (always, for a ``float64`` result),
  the file's HISTORY holds ``uvfits_precision=float32`` or
  ``uvfits_precision=float64`` and the projection record holds
  ``uvfits_precision``; RadioSim's reader refuses a record whose stated
  precision is not the stored one. A file that stated none (a
  single-precision result) records none.

Readers measured with each width (``BITPIX -32`` and ``-64`` files written by
this export):

.. list-table::
   :header-rows: 1

   * - Reader
     - ``float32``
     - ``float64``
   * - CASA 6.7.6 ``importuvfits``
     - imports
     - refuses
   * - pyuvdata 3.2.1 and 3.2.4
     - reads
     - reads
   * - Astropy 7.1.0 (``astropy.io.fits``)
     - reads
     - reads
   * - eht-imaging 1.3.2 ``load_uvfits``
     - refuses (it expects Stokes as ``CTYPE3``)
     - refuses (same)

CASA's ``importuvfits`` names each antenna by its number, and no UVFITS
content changes that. casacore's ``MSFitsInput::fillAntennaTable``
(``msfits/MSFits/MSFitsInput.cc``) writes the ``ANTENNA`` table's ``NAME``
from the AN table's ``NOSTA``, as the number itself (``"1"``) or, with
``antnamescheme='new'`` and ``TELESCOP`` ``VLA``, ``EVLA`` or ``CARMA``, as
``VA01``, ``EA01`` or ``CA1``; it writes ``ANNAME`` to ``STATION``. CASA 6.7.6
did exactly that with RadioSim's ``float32`` files (6 antennas named
``Ant1`` to ``Ant6``, telescope names MeerKAT and VLA, both schemes): ``NAME``
``1`` to ``6`` (``VA01`` to ``VA06`` for VLA under ``new``), ``STATION``
``Ant1`` to ``Ant6``. So the names are kept, in ``STATION``. A Measurement Set
export keeps them in ``NAME``, since CASA reads it directly.

A Measurement Set identifies an antenna by its row in the ``ANTENNA`` table
(``ANTENNA1`` and ``ANTENNA2`` hold row numbers). RadioSim writes one row per
antenna, in order of antenna number, with the antenna's name in ``NAME``. When
the numbers are not 0, 1, 2, ... it keeps them in the ``ANTENNA`` table keyword
``radiosim_antenna_numbers``, one per row, and ``read_measurement_set`` returns
them; CASA and pyuvdata see the rows, 0 to N-1. (pyuvdata's own writer adds a
nameless antenna at the Earth's centre for every unused number, which CASA
counts.) Measured with antennas numbered 1 to 3 and 5, 9 and 30: CASA 6.7.6
``msmetadata`` reports 3 antennas for both files. Reading such a file back as an
instrument (``format: measurement_set``) gives the row numbers.

The same export fills two fields pyuvdata leaves empty.
``OBSERVATION.TIME_RANGE`` runs from the start of the first exposure to the end
of the last. ``FEED.POL_RESPONSE`` is the identity, what CASA's
``importuvfits`` writes for linear and for circular feeds: the receptors named
by ``POLARIZATION_TYPE`` and ``RECEPTOR_ANGLE``, without leakage. A leakage
simulated with ``jones.D`` is in the visibilities and is not described there.

A UVFITS file holding an antenna number above 254 is written with a caution,
``UvfitsAntennaNumberWarning``, given once per run: RadioSim refused such
numbers before, and CASA 6.7.6 ``importuvfits`` imported every such file
tried, numbered up to 1,036, 2,047, 3,000 and, in one further measurement,
16,777,216, and the ``float32`` files of 256 and 300 antennas numbered from 1.
pyuvdata's writer gives its own warning for numbers above 255, that they may
crash ``importuvfits``; none of those files did. A file of any size that keeps
antenna number 0 failed to import, as described above.

An antenna name holding NUL is refused when the instrument is resolved, before
any run and whatever the output, because no result format can store it; the
message names the antenna.

An output path the file system cannot take is refused before the run, with
the cause in words rather than a raw ``OSError``: a directory on the way
without search (execute) permission is named, and so is a name the file
system refuses as too long. Whether a name is too long is asked of the file
system itself (a lookup of the name in the nearest existing directory, which
creates nothing), because file systems count differently: APFS holds 255
UTF-16 code units, so 255 ``a``, 255 ``é`` or 255 ``測`` but only 127 emoji
outside the Basic Multilingual Plane. The writers first write a temporary
sibling whose name is the final name plus 38 characters (plus 41 for a
Measurement Set or a staged config-mode run directory), so the final name must
leave room for it, and in config mode so must ``run_subdir`` and the result
file inside the staged run directory. Measured on APFS: an HDF5 name of 214
``測`` plus ``.h5`` (217 characters, 645 bytes in UTF-8) is written and one of
215 is refused before the run, and likewise for 214 and 215 ASCII characters
plus ``.h5``. The path limit (``pathconf`` ``PC_PATH_MAX``, 1024 on APFS) is
counted in bytes, as the kernel counts it.

Other refusals still come after the run. Those known are the ones that depend
on the computed visibilities (a non-finite sample, an autocorrelation that is
not real) and failures of the filesystem itself. A FITS header card holds
printable ASCII only, so UVFITS escapes the HISTORY characters outside it. In
the ``RADIOSIM_PROJECTION_JSON=`` record, which is JSON, such a character (a
non-ASCII letter in the antenna layout's path, DEL in an antenna name) becomes
a ``\uXXXX`` escape that decodes to the same string. A HISTORY line of the
result that holds such a character is written as
``RADIOSIM_HISTORY_LINE_JSON=`` followed by the whole line as a JSON string in
which the backslash, the quote and the space are escaped as well; ``json``
decodes it, its cards joined, to the original line. A line of printable ASCII
is written as it is, unless it starts with ``RADIOSIM_HISTORY_LINE_JSON=``, in
which case it is written in that form too. A Measurement Set stores every line
as UTF-8.

The four
``collision_policy`` values are ``error``, ``replace``, ``suffix``, and
``prompt``. Only ``prompt`` may ask a question, only for a valid owned run on
an actual TTY. A manifest safely defines run-directory ownership.

The visualization controls are ``plot_results``, ``open_plots_in_browser``,
``plotting_backend`` (only ``bokeh`` is implemented), and
``visibility_phase_unit``, which is exactly ``radians`` or ``degrees`` and
changes only the displayed phase axis. Configured plots render into the staged
run directory and their published paths are opened last. Removed workflow
fields are rejected with exact migration text; see :doc:`../migration_guide`.

Numbers with an exponent
------------------------

Write a number with an exponent with both a decimal point and the exponent's
sign: ``1.0e+8`` or ``1.e+8``. PyYAML reads an unquoted ``1.0e8``, ``1e8`` or
``1e+8`` as text, and ``1.0e-8`` as a float but ``1e-8`` as text. In
``channel_frequencies_hz`` and ``channel_widths_hz`` the rejection names the
entry, its text, and a spelling of the number that YAML reads as a float.

Loading and serialization
-------------------------

.. code-block:: python

   from radiosim.io import dump_config, load_config

   bundle = load_config("configs/config.yaml")
   runtime = bundle.runtime
   print(runtime.instrument.source)

   dump_config(input_model, "copied-config.yaml")

``load_config`` returns ``ResolvedConfiguration(runtime, workflow,
provenance)``. ``dump_config`` accepts only a strict ``RadioSimConfig`` input
model. Resolved paths and result provenance are not serialized as input YAML.

Path and override rules
-----------------------

- YAML-relative paths use the YAML file's parent.
- Mapping/model relative paths require ``base_dir``.
- Explicit path overrides use the captured invocation directory.
- ``~`` is expanded and environment-variable syntax is rejected.
- Input paths are checked before backend or scientific loading.
- An instrument path override is valid only for ``layout_file`` sources.
- Location and frequency overrides replace complete typed values.
- Precedence is ``explicit override > document value > declared default``.

Nested FITS beam paths follow the same source bases. Shared sources are recorded
as ``beams.beam.path``; assignment sources use indexed keys such as
``beams.assignments[0].beam.path``. Checked inputs must be readable regular
files. Resolution normalizes and fingerprints these declarations without
reading BeamFITS content.

Beam declarations
-----------------

``beams.mode`` is one of ``analytic``, ``shared_fits``,
``per_antenna_fits``, or ``mixed``. See :doc:`beam_models` for the complete
tagged shapes and all five analytic model variants. Schema validation and path
resolution accept all four modes, and ``Simulator.setup`` resolves and loads
all four through one canonical ``BeamSystem``. Path validation alone does not
read FITS content; setup performs canonical antenna assignment, validates the
accepted FITS subset named by the source's ``normalization`` literal, and loads
every required handler atomically.
Point-source, HEALPix, observability, sampling-advice, and result-provenance
paths consume the same loaded state. FITS failures never fall back to analytic
evaluation.

An ``allow_network`` known-telescope source conflicts with global offline mode.
Validation and offline tests never enumerate the live registry.

Two optional blocks describe the *mount and the dish* rather than the beam
model, so they are accepted in all four modes:

.. code-block:: yaml

   beams:
     mode: analytic
     model:
       kind: circular_aperture

     pointing:                              # optional; absent = no offset
       default:                             # optional array-wide default
         form: azimuth_tilt                 # required: azimuth_tilt or
         azimuth_offset_deg: 0.0            #   hour_angle_declination
         elevation_offset_deg: 0.0
       per_antenna:                         # optional; overrides the default
         - antenna: {kind: number, number: 1}
           form: azimuth_tilt
           azimuth_offset_deg: 90.0
           elevation_offset_deg: 0.25

     surface_error:                         # optional; absent = no Ruze factor
       default:
         rms_surface_error_m: 0.001
       per_antenna:
         - antenna: {kind: name, name: ANT0}
           rms_surface_error_m: 0.004

``pointing`` is a deterministic mount mispointing and ``surface_error`` is the
Ruze random-surface RMS. Every pointing entry states its ``form``:
``azimuth_tilt`` (``azimuth_offset_deg``, ``elevation_offset_deg``; every
mount) or ``hour_angle_declination`` (``hour_angle_offset_deg``,
``declination_offset_deg``, each in ``[-180, 180]``; ``equatorial`` mounts
only). A field of the other form is rejected, an omitted angle of the stated
form is zero, and an ``hour_angle_declination`` entry on another mount is
rejected at setup; :doc:`beam_models` gives the exact geometry and the
exact factor. Both blocks follow the same rules as the rest of the strict
schema: ``per_antenna`` entries are keyed by the tagged antenna
reference and reject an unknown or repeated antenna, and every angle carries
``_deg`` while every length carries ``_m``.

Two rules are worth stating because they are what keeps an absent block honest:

- A block **every one of whose authored numbers is zero** is rejected. A
  present block with no effect is the configuration surface that accepts a
  value and discards it, which is exactly what ``jones``'s identity rejection
  exists to prevent. A zero *entry* alongside a non-zero sibling is accepted,
  and is the honest way to say that one antenna is perfectly pointed.
- An offset of exactly ``(0, 0)`` and an RMS of exactly ``0.0`` resolve to
  *absence*, not to a stored zero. A document authoring them is therefore
  bit-identical to a document authoring nothing — same cube, same beam
  fingerprints, same ``scientific_sha256``.

Aperture physics
----------------

``beams.aperture_physics`` is the optional array-wide block that adds a central
blockage, support-leg shadows, and a deterministic Zernike surface-height map
to the scalar analytic beam. It requires the normalization literal and at least
one effective child:

.. code-block:: yaml

   beams:
     mode: analytic
     model:
       kind: circular_aperture
       taper: {kind: uniform}

     aperture_physics:                      # optional; absent = no effect
       normalization: unmodified_ideal_aperture_v1
       blockage:                            # optional child
         central_diameter_ratio: 0.15       # exact float, 0 < epsilon < 1
         support_legs:                      # may be empty
           - {position_angle_deg: 0.0, width_m: 0.3}
           - {position_angle_deg: 180.0, width_m: 0.3}
       zernike_surface:                     # optional child
         convention: radiosim.real_unit_rms_disk_surface_height.v1
         modes:                             # non-empty
           - {n: 2, m: 0, surface_height_coefficient_m: 0.0005}

The block is only accepted on a pupil for which the design declares an exact
compact aperture-plane profile: ``circular_aperture`` with a ``uniform``,
``parabolic`` or ``parabolic_squared`` taper, and ``analytical_illumination``
with a ``parabolic`` or ``parabolic_squared`` taper profile. Gaussian, cosine
and numerical illuminations, the rectangular and elliptical families, and every
BeamFITS source are rejected with ``UnsupportedConfigError`` and a stable issue
code under ``beam.aperture_physics.*``. The ``mmode`` solver takes blockages,
support legs and Zernike surfaces alike (see the m-mode section above).
:ref:`stage1-aperture-physics` gives the
physics, the conventions and the published closed forms.

Three authoring rules follow the same discipline as ``pointing`` and
``surface_error``:

- a parent with neither child, and a ``zernike_surface`` whose coefficients are
  all zero, are exact identities and are rejected;
- ``position_angle_deg`` must lie in ``(-180, 180]`` and two legs may not
  resolve to the same angle. A leg is an *outward half-strip*, so a structure
  crossing the dish is two records 180 degrees apart, and a leg wider than an
  antenna's resolved diameter is rejected once the instrument resolves;
- every float field rejects ``bool`` and ``int``. ``width_m: 1`` is a
  schema error, not a silently widened ``1.0``.

``beams.surface_error`` may additionally carry a nested ensemble-power
declaration:

.. code-block:: yaml

     surface_error:
       default:
         rms_surface_error_m: 0.001
         error_beam_diagnostic:
           kind: gaussian_covariance_power
           correlation_length_m: 0.25

``correlation_length_m`` is the one-over-e correlation length of a real,
zero-mean, jointly Gaussian, second-order stationary surface-error field. The
declaration requires a positive ``rms_surface_error_m`` on the same record, is
accepted only on the supported pupils above, and supports only
``float32``/``float64`` beam precision (the ``default`` precision). It selects an ensemble-power record; it
never creates a deterministic error-beam voltage and never changes a
cross-baseline visibility.

Beam squint
-----------

``beams.squint`` is the optional array-wide block that samples the analytic
beam at two oppositely displaced native-feed directions and composes them
into the ``E`` factor, following the exact Cotton/Uson arcsine frequency law.
It is a strict default-plus-per-antenna block, like ``pointing`` and
``surface_error`` above, but has **no per-antenna suppression form**: every
antenna not named by a ``per_antenna`` record inherits ``default``, and an
array in which some antennas must not squint while others do is authored with
no ``default`` and one record per squinting antenna.

.. code-block:: yaml

   beams:
     mode: analytic
     model:
       kind: circular_aperture

     squint:                                # optional; absent = no effect
       default:                             # optional array-wide default
         convention: differential_pointing_exact_v1
         reference_frequency_hz: 1.5e8
         per_feed_offset_deg_at_reference: 2.0
         mechanical_feed_position_angle_deg: 35.0
         positive_native_feed: x
       per_antenna:                         # optional; overrides the default
         - antenna: {kind: number, number: 1}
           convention: differential_pointing_exact_v1
           reference_frequency_hz: 1.5e8
           per_feed_offset_deg_at_reference: 3.0
           mechanical_feed_position_angle_deg: -45.0
           positive_native_feed: y

Every squint record carries all five fields: ``convention`` is
``cotton_uson_exact_v1`` for circular feeds (``r``/``l``) and
``differential_pointing_exact_v1`` for linear feeds (``x``/``y``), and a
mismatch is a ``ConfigSemanticError`` (``beam.squint.convention_feed``); ``reference_frequency_hz`` is a positive
finite frequency in Hz; ``per_feed_offset_deg_at_reference`` is the
displacement of **one** hand and must lie in the open interval ``(0, 90)`` —
the total feed-to-feed separation is twice it;
``mechanical_feed_position_angle_deg`` is the physical off-axis feed
direction in the dish body frame, measured North through East (for a Nasmyth
mount, at zero elevation), required in ``(-180, 180]`` and never wrapped for
the author; and ``positive_native_feed`` is one of ``x``, ``y``,
``r``, or ``l`` and must belong to the antenna's resolved receptor basis
(``x``/``y`` require ``linear``, ``r``/``l`` require ``circular``) — its basis
partner (``x``/``y`` or ``r``/``l``) receives the negative displacement
automatically; no second label is authored. :doc:`beam_models` gives the
frequency law, the direction convention, the mount field rotation, and the
``E`` factorization; :doc:`jones_matrices` gives the chain-order consequence.

Rejections follow the same discipline as ``aperture_physics``:

- a ``beams.squint`` block with neither a ``default`` record nor any
  ``per_antenna`` record is an exact identity and is rejected;
- every domain violation — ``reference_frequency_hz``,
  ``per_feed_offset_deg_at_reference``, and
  ``mechanical_feed_position_angle_deg`` — is a ``ConfigSemanticError`` under a
  stable ``beam.squint.*`` issue code, checked on the ``default`` record and
  then ascending ``per_antenna`` indices, and every float field
  rejects ``bool`` and ``int``;
- ``beams.squint`` is accepted only when the resolved beams mode is
  ``analytic``; a ``shared_fits``, ``per_antenna_fits``, or ``mixed`` document
  carrying a squint block is rejected with ``UnsupportedConfigError`` before
  any antenna-reference matching, because a measured BeamFITS pattern may
  already contain the physical feed displacement and the accepted scalar
  subset carries no metadata by which RadioSim could prove it does not;
- an unknown or repeated ``per_antenna`` antenna reference is rejected exactly
  as ``beams.pointing`` rejects one, once the instrument resolves; and
- two further rejections need resolved instrument, receptor, or frequency
  state and so are raised at beam-system load rather than at the document
  stage: ``SquintFrequencyDomainError`` when the exact arcsine argument
  leaves ``[-1, 1]`` at any observation channel — RadioSim rejects rather
  than clips — and ``SquintReceptorBasisError`` when
  ``positive_native_feed`` does not belong to its antenna's resolved
  receptor basis. Neither needs a beam file, so ``radiosim validate`` reports
  both too, through ``Simulator.preflight()`` and the same
  ``check_beam_plans`` rules beam-system load applies.

An absent ``beams.squint`` block changes nothing at all — the same resolved
configuration, fingerprints, result bytes and logs as before.

Full-efield BeamFITS
--------------------

A BeamFITS source selects one of **two accepted subsets of the same file**
through the one field ``beams.beam.normalization``, and through nothing else:

.. code-block:: yaml

   beams:
     mode: shared_fits
     beam:
       kind: fits
       angular_interpolation: bilinear
       path: beams/shared.beamfits
       normalization: uvbeam_peak_common_v1   # or the default: peak
       time_convention: exp_plus_i_omega_t    # or exp_minus_i_omega_t

``time_convention`` states the sign of the time dependence of the file's complex
samples. It is required of a file with any complex sample, under either
``normalization``, and refused for a file whose samples are all real; both raise
``BeamTimeConventionError`` when the file is loaded. BeamFITS does not record it
and the two readings give different visibilities, so there is no default. See
:ref:`beamfits-time-convention`.

``peak`` is the accepted scalar subset that has always been there: the file's
response is read as one complex voltage on the diagonal of ``E``.
``uvbeam_peak_common_v1`` is the full-efield subset: the file's complete
complex ``data_array`` is converted by the frozen constant matrix
``M = [[0, 1], [-1, 0]]`` into the chain's own sky tangent pair — the one the
``P`` term delivers — and factorized against the antenna's own resolved
receptor, so
``E`` is a generally full 2x2 matrix. :doc:`beam_models` gives the conversion,
the factorization, and the cross-polar diagnostic.

The literal names an accepted *interpretation* of the committed bytes, not a
normalizing operation. RadioSim renormalizes nothing under either value
(unless ``file_normalization`` below is authored), and
the two are different readings of the same ``beam_type: efield`` file rather
than a strict widening of one another: a file the scalar subset accepts is
generally **rejected** by the full-efield subset, and the reverse.

The full-efield subset requires all of the following of the file, and rejects
anything else with the existing typed ``UnsupportedBeamTypeError``,
``UnsupportedBeamFeedError``, ``UnsupportedBeamBasisError``,
``UnsupportedBeamCoordinateError``, ``UnsupportedBeamPrecisionError``,
``BeamAngularDomainError``, ``NonFiniteBeamResponseError`` or
``BeamNormalizationError`` family:

- ``beam_type: efield`` on a ``simple`` antenna in ``az_za`` pixel
  coordinates, on a fixed mount (the :ref:`files that stay refused <beamfits-refused-variants>` are
  listed with the reason) — assigned only to instrument antennas
  that resolve to the ``fixed`` mount or to no mount; a rotating or ``equatorial`` antenna mount is rejected during
  setup with ``FullEfieldMountError``, because the composed ``E`` already
  carries the full sky-to-beam-frame rotation;
- a two-element vector axis whose stored ``basis_vector_array`` is **exactly**
  the native identity, at either real floating width, and finite;
- native complex data of exactly ``complex64`` or ``complex128``, finite
  everywhere; a ``float128`` beam precision (``default: float128``, as in the
  ``extended`` preset) keeps its existing
  ``UnsupportedBeamPrecisionError``;
- the feed pair ``x``, ``y`` or ``r``, ``l``, stored in either order, or one
  feed of it, whose feed angles, derived x-orientation and basis agree with
  **every** antenna the file is assigned to, as resolved by the ``receptors``
  section — a file whose metadata matches one antenna and not another is
  rejected, not silently reused. Rows are matched by label. An antenna with a
  feed pair needs both rows. A ``single_feed`` antenna needs, and reads, the row
  of its own label, from a one-feed or a two-feed file: its ``orientation_deg``
  must be that row's feed angle, and its ellipse the ideal one of the label
  (``ellipticity_deg`` ``0`` for ``x`` and ``y``, right- and left-handed ``45``
  for ``r`` and ``l``). Any other ellipse, or a tabulated one, would never be read
  and is rejected with ``UnsupportedFeedGeometryError``;
- unit bandpass, ``data_normalization: peak``, and a full-visible-hemisphere
  grid whose zenith row satisfies the de-spin predicate
  ``J(az_uv) = J(az_ref) R(az_uv - az_ref)`` and whose azimuth seam satisfies
  the second-difference continuity predicate; and
- a **full-stored-grid** unit peak at every intrinsic frequency: below-horizon
  rows, when stored, participate in that maximum, so a file that is unit-peak
  only over the visible rows is rejected.

Two opt-in fields let a file exported by an electromagnetic solver meet the
last three items without converting it first. Both are accepted only with
``uvbeam_peak_common_v1``, and both change RadioSim's private copy, never the
file:

.. code-block:: yaml

   beams:
     mode: shared_fits
     beam:
       kind: fits
       angular_interpolation: bilinear
       path: HERA_NicCST.beamfits
       normalization: uvbeam_peak_common_v1
       file_normalization: physical
       zenith_row_tolerance: 0.001
       time_convention: exp_plus_i_omega_t   # state the exporter's own

- ``file_normalization: physical`` (default ``peak``) requires
  ``data_normalization: physical`` and a positive bandpass, divides every
  intrinsic channel by its full-stored-grid maximum, and resets the bandpass to
  one.
- ``file_normalization: solid_angle`` does the same for
  ``data_normalization: solid_angle``. pyuvdata defines that label as the peak
  beam divided by its integral over the sphere. RadioSim reads that as one
  positive constant per channel, common to both feeds, so dividing by the
  channel maximum (taken over both feeds) gives back the peak beam whatever the
  integral was. This is an assumption: pyuvdata does not say whose integral an
  E-field file uses, and a file whose producer divided each feed by its own
  integral has feeds scaled relative to each other in a way RadioSim cannot
  see.
- ``zenith_row_tolerance`` (unset by default, ``0 < t <= 0.1``) bounds the
  spread of the de-spun zenith row to ``atol + t * scale`` instead of the
  strict ``atol + rtol * scale`` (``1e-12 + 1e-10 * scale`` for
  ``complex128``, ``32`` machine epsilons of ``float32`` in both terms for
  ``complex64``), and replaces the row by its de-spun azimuth mean
  :math:`\bar J R(az_{uv})`. It runs first. Solver exports hold this row to
  about ``1e-4``; the HERA Vivaldi file reaches ``3.3e-3`` in its
  extrapolated 45 MHz channel, and every intrinsic channel is checked.

Without them such a file is refused, and the message names the field to set.

.. _beamfits-refused-variants:

**Files that stay refused.** pyuvdata's ``UVBeam`` can hold more than RadioSim
reads. Each of these is refused by name, and the message gives the reason:

.. list-table::
   :header-rows: 1

   * - File
     - Why
   * - ``beam_type: power``, with or without cross products
     - It stores :math:`J J^\dagger`, which fixes the voltage response
       :math:`J` only up to a unitary matrix in each direction. Two dipole-like
       responses with one power beam, 40 degrees from the zenith, differ by
       0.11 on a 1 Jy source that is 30 % polarized, and by 0.20 on an
       unpolarized one between antennas with different responses.
   * - ``pixel_coordinate_system: healpix``
     - pyuvdata averages the azimuth and zenith-angle components of neighbouring
       pixels, but that basis turns about the zenith. For a short dipole of unit
       peak the interpolated field is wrong by up to 0.99 within one pixel of
       the zenith, at ``nside`` 32 and at 128. Regridding the file with pyuvdata
       goes through the same interpolation; export an az/ZA grid from the source
       of the beam.
   * - ``pixel_coordinate_system: orthoslant_zenith``
     - pyuvdata defines no interpolation for it and no basis for its vectors.
   * - ``antenna_type: phased_array``
     - Element locations, delays and a coupling matrix describe a station and
       need beamforming weights; RadioSim reads one antenna's response.
   * - three-component vectors
     - A far field has no radial component; write the two tangential ones.
   * - a ``mount_type`` other than ``fixed``
     - The pattern would not be fixed to the ground frame the composed ``E``
       rotates the sky into.

``beams.squint`` and ``beams.aperture_physics`` are both accepted only on the
``analytic`` beams mode, so neither can be combined with either BeamFITS
subset; a document that authors one alongside a FITS source is rejected with
``UnsupportedConfigError`` before any antenna-reference matching. The
``normalization`` literal is authorable **only** on a ``kind: fits`` source
block — writing it on an analytic model, on ``beams.aperture_physics``, or on
``beams.squint`` is Pydantic's own ``extra_forbidden``, and an unrecognized
value is Pydantic's own ``literal_error``.

Nothing else in the document changes, and the literal does not touch the
accepted ``peak`` path.

.. _thermal-noise-declarations:

Thermal-noise declarations
--------------------------

``noise`` adds thermal noise to the finished cube. The section is optional.
Without it the run adds no noise and keeps both fingerprints. There is no
``enabled: false``; delete the section instead. Every choice the physics does
not settle is required and has no default:

.. code-block:: yaml

   noise:
     seed: 20261208                       # integer in [0, 2**63)
     generator: radiosim.philox4x32-10.box-muller.v1  # or oskar.philox4x32-10.box-muller.v1
     model: independent                   # or baseline_covariance, array_covariance
     receiver:
       sefd_per_receptor_jy: 400.0        # or t_rx_k with effective_area_m2
     sky_temperature: run_autocorrelations  # or excluded
     autocorrelations: noise_and_receiver_bias  # or receiver_bias_only
     bandwidth_factor: 1.0                # optional; absent means the channel width
     store_noiseless: true                # or false
     weights_export: sample_count         # or inverse_variance

Rules checked before the run:

- ``model`` says what is correlated with what: nothing (``independent``), the
  four products of one baseline (``baseline_covariance``), or every two products
  of the array (``array_covariance``). The last two include the strong-source
  term. The variance of each product is the same under all three.
- ``receiver`` takes exactly one of ``sefd_per_receptor_jy`` and ``t_rx_k``.
  ``t_rx_k`` needs ``effective_area_m2``, a configured area or
  ``from_beam_solid_angle`` (the area the run's own beam implies); an SEFD
  refuses it.
- ``aperture_physics`` (``in_pattern`` or ``divided_out``) is accepted only
  with ``from_beam_solid_angle``. The run requires it when ``beams`` carries an
  ``aperture_physics`` block (``noise_beam_area_aperture_choice_required``) and
  refuses it otherwise (``noise_beam_area_aperture_choice_unused``).
- Each receiver quantity is a number, a receptor pair (``{x: ..., y: ...}``
  or ``{r: ..., l: ...}``, always both receptors), an inline table
  (``default``, ``antennas`` keyed by antenna number, ``interpolation``; each
  value a number, a frequency table or a pair) or a ``file`` (with
  ``interpolation``, and an optional ``receptor`` column).
  ``interpolation`` (``exact`` or ``linear``) is required for a file or an
  inline frequency table and refused otherwise. See
  :doc:`thermal_noise` for the receptor and beam-area rules.
- ``autocorrelations`` is required unless ``baseline_selection.correlations``
  is ``cross``, and refused when it is.
- ``generator: oskar.philox4x32-10.box-muller.v1`` draws the noise of an OSKAR run
  with the same seed. It needs ``model: independent``, ``sky_temperature:
  excluded``, a seed below ``2**32``, and ``autocorrelations``
  ``oskar_noise_and_bias`` or ``oskar_noise_only``, two values that RadioSim's own
  generator refuses. ``setup()`` also refuses receptors, channels or times that
  one OSKAR run cannot hold.
- ``weights_export: inverse_variance`` with ``receiver_bias_only`` is refused
  when autocorrelations can be published.
- ``setup()`` refuses a table that misses an antenna or a channel, names an
  antenna the instrument does not have, or would need extrapolation.

:doc:`thermal_noise` gives the physics, the generator, the result fields and
the file contents.

Jones-term declarations
-----------------------

``jones`` selects which optional instrumental Jones terms corrupt the simulated
visibilities. The whole section is optional and every term inside it is
optional. Omitting it selects the current empty optional-term inventory and
adds no Jones-term component to ``scientific_sha256``. The always-present beam,
receptor, reporting-basis, and geometric factors still apply. In particular,
omitting ``jones`` does not restore the earlier receptor convention or its
polarized linear values.

RadioSim implements ten configurable terms today, and every letter this
section accepts names a term that runs. Eight are per-antenna chain terms: ``G``
(complex electronic gain), ``B`` (bandpass), ``Rc`` (cable reflection), ``Kd``
(instrumental delay), ``X`` (cross-hand phase and delay), ``D`` (polarization
leakage), ``T`` (troposphere) and ``Z`` (ionosphere). The first five are
diagonal, and so is ``T``; ``D`` and a ``Z`` with Faraday rotation are not.
``Kd``, ``X``, ``Z`` and a ``T`` with no opacity are unitary. ``T`` and ``Z``
are direction-dependent. The ``P`` slot of the chain, the receptor-frame
rotation, is not configured here: ``receptors.frame`` sets it (see
:ref:`receptors.frame <receptor-frame-config>` and :doc:`jones_terms`), and a ``jones.P`` block
is rejected with a pointer there.

The other two — ``M`` (per-baseline closure error) and ``Q`` (time and bandwidth
smearing) — are **not** chain terms. They are baseline-dependent and apply by
Hadamard product to the visibilities rather than as a factor of any antenna's
Jones matrix, which is why ``M`` is the one term that breaks closure phase and
why ``Q`` is configured by two switches and nothing else: its channel width and
its integration time come from the observation, not from the term.

.. code-block:: yaml

   jones:
     value_convention: casa_disk # required here: G, X, D and M carry complex values
     G:
       amplitude_error: 0.02
       phase_error_rad: 0.1
       per_antenna:
         - antenna: 12
           feed: 0
           amplitude_error: 0.05
       time_model:
         kind: linear_drift
         rate_per_hour: 0.01
     B:
       model:
         kind: polynomial
         coefficients: [1.0, 0.0, -0.05]
     Rc:
       amplitude: 0.01           # 0 < |A| < 1, rejected outside
       cable_delay_s: 1.5e-7
     Kd:
       delay_s: 1.0e-9
       reference_frequency_hz: 1.15e+8  # required; 0.0 = zero frequency
     X:
       phase_rad: 0.1
       delay_s: 0.0
       reference_frequency_hz: 1.15e+8  # required; 0.0 = zero frequency
     D:
       d_terms:
         kind: explicit          # explicit | ixr | frequency_polynomial
         d0: [0.02, 0.0]
         d1: [0.0, 0.02]
     P:
       enabled: true             # the whole block; P has no free parameter
     T:
       zenith_delay:
         kind: saastamoinen      # explicit | saastamoinen
         wet_model: saastamoinen # saastamoinen | explicit (+ zenith_wet_delay_m)
       surface_meteorology:      # at the reference position; carried to each antenna
         pressure_hpa: 1013.25   # total barometric pressure
         temperature_k: 288.15
         relative_humidity_percent: 60.0
         saturation_vapour_pressure: itu_r_p453_water  # | itu_r_p453_ice | bolton_1980
         temperature_lapse_rate_k_per_km: 6.5
       geoid_undulation_m: 20.0  # N at the site; height above sea level = h - N
       mapping_function: niell   # simple | niell; required, no default
       antenna_geometry: per_antenna  # | array_reference; required, no default
       minimum_elevation_deg: 5.0
       opacity:                  # optional; absent means transparent
         model: per_channel      # | itu_r_p676_12_annex2 (1-350 GHz only)
         zenith_opacity: [0.02]  # one value per channel
         mapping_component: hydrostatic  # | wet
     Z:
       tec:
         kind: constant          # constant | gradient
         vertical_tec_tecu: 10.0
       antenna_geometry: per_antenna  # | array_reference; required, no default
       shell_height_km: 350.0
       minimum_elevation_deg: 5.0
       faraday:                  # optional; absent means phase only
         rotation_measure_rad_m2: 0.5
     M:
       per_baseline:             # keyed by the ordered antenna-number pair
         - antennas: [0, 1]
           matrix: [[[1.02, 0.03], [0.98, -0.01]],
                    [[0.97, 0.01], [1.04, 0.02]]]
     Q:
       bandwidth_smearing: true  # both switches required; no default
       time_smearing: true
       bandwidth_delay_terms: [Rc, Kd, X, T, Z]  # which delays smear the channel; or []

``Kd`` and ``X`` each require ``reference_frequency_hz``, with no default: the
frequency at which their delays add no phase, as CASA's ``K`` and ``KCROSS``
solutions have one. ``0`` references the delays to zero frequency, which is
what releases before the field did. A block without it is rejected by name.

``value_convention`` is the one key of the section that is not a term. It says
whether the complex ``G``, ``B``, ``X``, ``D`` and ``M`` values are written in
RadioSim's internal convention, which is what CASA reads from the Measurement
Set and UVFITS files RadioSim writes (``casa_disk``), or in the conjugate
convention of a pyuvdata ``UVData`` object, UVH5 and hera_sim (``pyuvdata``).
It has no default: a document with a non-zero ``G`` phase, an ``X`` phase, or
a ``B``, ``D`` or ``M`` value with an imaginary part is rejected without it,
and a document with none of those is rejected with it. See
:ref:`jones-value-convention` for the rule term by term, what it does not
cover, and the measured CASA and hera_sim mappings.

Terms are applied in the canonical chain order regardless of the order the keys
appear in the document, so two files that enable the same terms produce the same
visibilities and the same fingerprint.

There is no ``enabled: false``. To disable a term, delete its block — and a
block whose resolved parameters make the term exactly the identity is
*rejected*, because a term that cannot change the visibilities is
indistinguishable from no term at all. A ``jones:`` key present with nothing
under it is rejected for the same reason.

A mount type outside the five the receptor frame models (``alt-az``,
``equatorial``, ``fixed`` and the two Nasmyth hands) is rejected whether or not
a ``jones:`` section exists. A rotating mount needs no Jones term: the receptor
frame decides how its feeds point.

``jones.M`` is keyed by *baseline* rather than by antenna: an ordered pair the
resolved baseline selection does not contain is rejected, and so is a repeated
pair. Its neutral value is ``1`` in every entry rather than the identity matrix,
because the product is elementwise — see :doc:`jones_terms`.

``per_antenna`` entries are keyed by antenna **number** and validated against
the resolved instrument, so an unknown number, a repeated ``(antenna, feed)``
pair, or a feed index outside ``{0, 1}`` each fail with a message naming the
term. ``X`` is the one exception to the ``feed`` key: its parameter is the
relative phase *between* an antenna's two feeds, so its entries are keyed by
antenna alone. Every ``jones`` rejection is raised before any beam is loaded,
any sky model is fetched, or any network access happens.

Write floats in scientific notation with a signed exponent — ``1.0e+8``, not
``1.0e8`` — because YAML 1.1 parses the unsigned form as a string.

See :doc:`jones_terms` for each term's mathematics, units, citation, and full
field list, and for where the enabled terms are recorded in the outputs.

Receptor declarations
---------------------

``receptors`` describes the *receiving* receptors: which pair of orthogonal
feeds each antenna carries and which single basis the whole array is reported
in. It is a separate concern from ``beams``, which describes how each reflector
aperture is *illuminated*. The two vocabularies do not overlap: ``receptors``
owns ``basis``, ``feed_rotation_deg``, and ``output_basis``, while ``beams``
owns ``illumination``, ``taper``, and edge angles.

The whole section is optional. Omitting it is exactly equivalent to::

   receptors:
     default:
       basis: linear
       feed_rotation_deg: 0.0
     overrides: []
     output_basis: auto

``default.basis`` is exactly ``linear`` (feeds ``x``, ``y``) or ``circular``
(feeds ``r``, ``l``, IAU sense). Every antenna carries an ideal orthogonal
pair, a general pair given by ``feeds``, or one feed given by ``single_feed``
(both below). ``default.feed_rotation_deg`` is a finite static offset from
the nominal orientation of the selected basis, in degrees.
``output_basis`` is ``auto``, ``linear``, or ``circular``, and selects the one
basis every reported visibility is expressed in.

Homogeneous circular, resolved automatically:

.. code-block:: yaml

   receptors:
     default:
       basis: circular
     output_basis: auto      # resolves to circular_rl

Homogeneous linear rotated 45 degrees:

.. code-block:: yaml

   receptors:
     default:
       basis: linear
       feed_rotation_deg: 45.0

Heterogeneous rotations within one basis, per antenna:

.. code-block:: yaml

   receptors:
     default:
       basis: linear
     overrides:
       - antenna: {kind: number, number: 3}
         feed_rotation_deg: 30.0
       - antenna: {kind: name, name: HERA-11}
         feed_rotation_deg: -15.0

Heterogeneous bases, with the common output basis named explicitly:

.. code-block:: yaml

   receptors:
     default:
       basis: linear
     overrides:
       - antenna: {kind: number, number: 7}
         basis: circular
     output_basis: circular    # every antenna transformed into R/L

Circular-native receptors reported in a linear basis:

.. code-block:: yaml

   receptors:
     default:
       basis: circular
     output_basis: linear

``overrides`` entries use the same tagged ``antenna`` references as
``instrument.diameter_overrides`` and ``beams.assignments``, so
``{kind: number, number: N}`` and ``{kind: name, name: NAME}`` are both
accepted. Each entry must set at least one of ``basis``,
``feed_rotation_deg``, ``parked_feed_angle_deg``, ``feeds`` or
``single_feed``, and no two entries may resolve to the same canonical antenna.

.. _receptor-feed-pairs:

**General feed pairs.** In place of ``basis`` and ``feed_rotation_deg``, the
default block or an override may give ``feeds``: two feeds that are elliptical,
not orthogonal, or both. Every field is required.

.. code-block:: yaml

   receptors:
     default:
       feeds:
         labels: linear        # products reported as XX, XY, YX, YY
         handedness: iau       # ieee | iau | optics
         first:  {orientation_deg: 88.0, ellipticity_deg: 2.5}   # the x feed
         second: {orientation_deg: -1.0, ellipticity_deg: -1.5}  # the y feed
     frame: az_za
     antenna_geometry: per_antenna

``orientation_deg`` is the position angle of the feed's polarization ellipse,
North through East, in the same frame and sense as ``feed_rotation_deg``.
``ellipticity_deg`` is in ``[-45, 45]``: ``tan|eps|`` is the axis ratio, ``0``
a linear feed and ``+-45`` a circular one. Its sign is the handedness, read
under ``handedness``: ``ieee`` and ``iau`` are the same reading (positive is
right-handed, the feed whose auto-correlation is ``(I + V)/2`` with IAU Stokes
``V``); ``optics`` is the opposite (Born and Wolf). The feed's response row in
``(North, East)`` is
``cos(eps) (cos t, sin t) + i s sin(eps) (-sin t, cos t)`` with ``s = +1``
(``ieee``, ``iau``) or ``-1`` (``optics``), so ``eps = 0`` at ``t = 90 + chi``
and ``t = chi`` reproduces the ideal linear pair rotated by ``chi``, and
``eps = +45`` and ``-45`` at ``t = chi`` the ideal circular pair.

A general pair is reported **natively**: its four products carry the labels
``labels`` names, and ``output_basis`` must resolve to that basis (another
basis is refused with ``UnsupportedBasisTransformError``, because no unitary
transform is defined for a pair without an ideal native basis). Two feeds
matched to the same polarization (``|det C|`` below ``1e-9``) are refused with
``DegenerateFeedPairError``. An override that turns a general-pair antenna back
into an ideal one must give both ``basis`` and ``feed_rotation_deg``. A general
pair is refused, with ``UnsupportedFeedGeometryError``, by full-efield beams,
the ``mmode`` solver and the UVData, UVFITS and Measurement Set exports; see
:doc:`jones_matrices`.

.. _receptor-single-feeds:

**Single feeds.** An antenna with one receptor gives ``single_feed`` in place
of ``basis``, ``feed_rotation_deg`` and ``feeds`` (in ``default`` or an
override). Every field is required.

.. code-block:: yaml

   receptors:
     default:
       basis: linear
     overrides:
       - antenna: {kind: number, number: 0}
         single_feed:
           label: x              # x | y (XX..YY) or r | l (RR..LL)
           handedness: iau       # ieee | iau | optics
           orientation_deg: 90.0 # an ideal x feed: X is East
           ellipticity_deg: 0.0
     frame: az_za
     antenna_geometry: per_antenna

``label`` is the correlation slot the feed reports under (``x`` and ``r`` are
slot 0, ``y`` and ``l`` slot 1); the ellipse fields are those of one feed of a
``feeds`` pair. ``C`` is the feed's response row in its slot and an exact zero
row in the other. A baseline forms only the products both its antennas have a
receptor for: one between two single feeds, two between a single feed and a
pair, four between pairs. A product a baseline does not form is **absent**:
``flags`` is ``True``, ``weights`` is ``0`` and the value is NaN (with noise,
``noise_sigma`` is NaN there too); it is never a zero. ``output_basis`` must
resolve to the label's basis, because a lone feed measures one component of
the field and no basis change exists for it. ``D`` and ``X`` are refused in a
run with a single-feed antenna, as is a ``per_antenna`` entry of ``G``, ``B``,
``Rc`` or ``Kd`` that names the absent feed, or an ``M`` entry other than ``1``
on a product a baseline does not form (``SingleFeedTermError``). The analytic
``short_dipole`` beam, the ``mmode`` solver and the UVData, UVFITS and
Measurement Set exports refuse a single feed; a full-efield BeamFITS file is read
by its own row (:ref:`files that stay refused <beamfits-refused-variants>`, and the file contract above
it); HDF5 keeps the absent products flagged. See
:doc:`jones_matrices`.

.. _receptor-frequency-tables:

**Feeds that vary with frequency.** In a ``feeds`` pair or a ``single_feed``,
any ``orientation_deg`` or ``ellipticity_deg`` may be a list, one value per
frequency of the block's ``frequency_table``. A single number beside a list
holds at every frequency, and both feeds of a pair share the one table.

.. code-block:: yaml

   receptors:
     default:
       feeds:
         labels: linear
         handedness: iau
         frequency_table:
           frequencies_hz: [100.0e6, 150.0e6, 200.0e6]
           interpolation: linear_angles   # exact | linear_angles | linear_response
           # outside_table: hold_edge_value
         first:  {orientation_deg: [88.0, 90.0, 93.0], ellipticity_deg: [1.0, 2.5, 5.0]}
         second: {orientation_deg: 0.0, ellipticity_deg: [-1.0, -1.5, -2.0]}
     frame: az_za

``interpolation`` is required and has no default. The two linear rules give the
same feed on a table frequency and a different one between:

* ``exact``: nothing is interpolated; every channel must be a table frequency
  (to ``1e-12`` relative).
* ``linear_angles``: each angle is linear in frequency. The orientation follows
  the path as written, so a feed turning through 180 degrees is written ``179``
  then ``181``; a step above 180 degrees is refused as a wrapped value.
* ``linear_response``: the feed's complex response row is linear in frequency
  and rescaled to unit norm, as a tabulated Jones matrix is usually read. Two
  neighbouring rows more than 90 degrees apart (a feed written at ``t`` and then
  ``t + 180``, whose voltage changes sign) are refused. The blend runs along the
  straight chord between the two rows, not along the feed's angles, so between
  nodes it is a different feed from ``linear_angles``: a linear feed tabulated
  at 0 and 80 degrees is at 17.24 degrees a quarter of the way up (``linear_angles``
  gives 20) and at 40 degrees halfway, where the two agree.

A channel outside the table is refused with ``ReceptorFrequencyTableError``
unless the table states ``outside_table: hold_edge_value``, which uses the edge
frequency's feed there. No table is continued along a slope. A pair whose feeds
meet at a channel between two sound frequencies is refused with
``DegenerateFeedPairError``.

A list whose values are all equal gives the same visibilities as the single
number, bit for bit; the fingerprints differ, because the table is part of
``receptor_sha256``. The labels do not vary with frequency, so ``output_basis``
must resolve to them as for any pair or single feed. A squinted beam uses the
feeds of its own channel. Full-efield beams, the UVData, UVFITS and Measurement
Set exports and the ``mmode`` solver (code ``mmode_receptor_frequency_table``)
refuse a tabulated receptor. Such an antenna has no one orientation, so its
``feed_rotation_rad`` and ``feed_angle_rad`` are NaN in the resolved receptor
and in HDF5; ``receptors/feed_geometry_json`` holds the table.

.. _receptor-frame-config:

``frame`` says which way the receptors of a beam with no feed orientation of
its own (a scalar beam, or a squinted one) point on the sky, on ``fixed``,
unspecified, ``alt-az`` and Nasmyth mounts. One array-wide value with **no
default**: ``celestial`` (celestial North/East at every direction, RadioSim's
behaviour before the setting existed), ``az_za`` (each direction's own vertical
circle: pyuvsim, matvis, WODEN and OSKAR), or ``ludwig3`` (the ground-fixed
frame, Ludwig's third definition about the boresight). It is required exactly
when it can change the result -- a sky with Stokes ``Q`` or ``U``, or antennas
that would not all be rotated alike -- and such a run that omits it is rejected
before the solver runs. ``equatorial`` antennas and full-efield beams are never
rotated by it. ``parked_feed_angle_deg`` (default block or override) is the
rotation of a rotating dish's feed frame about the zenith; ``ludwig3`` requires
it for every ``alt-az`` or Nasmyth antenna whose boresight is exactly the
zenith and rejects it everywhere else. See :doc:`jones_terms` (``P``) for the
formulas and messages.

``antenna_geometry`` is required with ``az_za`` and ``ludwig3``, has no default
and is rejected with any other frame: ``per_antenna`` takes the angles at each
antenna's own latitude, longitude and vertical, and ``array_reference`` takes
them at the array reference position for every antenna. ``array_reference`` needs
``array_reference_tolerance: {frame_angle_rad: ...}``, the largest error of one
antenna's feed angle you accept; a run whose largest possible error exceeds it is
refused. ``jones.T`` and ``jones.Z`` carry the same two fields for their
elevations, with ``slant_delay_m`` (and ``slant_opacity`` beside an ``opacity``)
and ``slant_tec_tecu``. See :ref:`antenna-geometry` for the bounds.

.. code-block:: yaml

   receptors:
     frame: ludwig3
     antenna_geometry: per_antenna
     default:
       parked_feed_angle_deg: 30.0

Correlation labels follow the resolved output basis. ``linear_xy`` reports
``XX, XY, YX, YY`` and ``circular_rl`` reports ``RR, RL, LR, LL``; the
correlation axis is the row-major flattening of the 2x2 visibility matrix in
both cases, so indices ``0`` and ``3`` are always the parallel hands. Read
``result.correlations`` and ``result.polarization_basis`` rather than assuming
the linear labels. See :doc:`jones_matrices` for the receptor mathematics and
the boundaries it does not cross.

The canonical sky brightness axes are ``(North, East)``. At zero feed rotation,
linear output is physically ``(X=east, Y=north)`` with feed angles
``(pi/2, 0)``. Consequently
``(XX,XY,YX,YY)=((I-Q)/2,(U-iV)/2,(U+iV)/2,(I+Q)/2)`` and
``XX-YY=-Q``. ``feed_rotation_deg`` rotates the physical pair; it does not
change which configured linear feed index means X/east (0) or Y/north (1).

Boundaries. ``output_basis: auto`` cannot resolve a mixed array and is rejected
with a count of linear and circular antennas; name the basis instead. A
``basis`` value other than ``linear`` or ``circular``, an antenna with more
than two feeds, and a receptor that varies with time are rejected. The ideal
``basis`` form takes one ``feed_rotation_deg`` number for both feeds; a single
feed, elliptical or non-orthogonal feeds, independent per-feed angles and
feeds that vary with frequency are given through ``single_feed`` or ``feeds``
above, with the refusals listed there.
``feed_rotation_deg`` is the **static** part of the orientation; the
direction-dependent part is the receptor frame, and the two compose into a
rotation by :math:`\chi_p+\beta_p(s)`. Receptor resolution reads each
antenna's ``mount_type`` only for the frame rules above. The
removed top-level ``feeds`` key is rejected with a pointer at this section; see
:doc:`../migration_guide`.
