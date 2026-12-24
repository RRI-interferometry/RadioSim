Earth orientation (IERS) and offline execution
==============================================

Where a source sits on the local sky depends on how far the Earth has rotated
and where its rotation axis points, and neither follows a formula exactly. The
International Earth Rotation and Reference Systems Service (IERS) measures and
predicts the two quantities a simulator needs:

* ``UT1 - UTC``: the difference between the time the Earth's rotation keeps and
  civil time. A UT1 error of ``dt`` rotates every source by
  ``omega_E * dt`` (``omega_E = 7.29e-5 rad/s``), which moves the fringe phase
  of an East-West baseline ``B`` by about ``2 pi (B / lambda) cos(dec)
  omega_E dt``. For a 300 m baseline at 200 MHz a 0.1 s error is about
  0.008 rad (0.45 degrees).
* Polar motion ``(x_p, y_p)``: the wander of the rotation axis, a few tenths of
  an arcsecond.

Both enter every ``ICRS -> AltAz`` transform and every apparent sidereal time
RadioSim evaluates.

One pinned table
----------------

RadioSim reads Earth orientation from exactly one table: the
``finals2000A.all`` file shipped inside the installed ``astropy-iers-data``
package. Both solvers use it:

* ``rime`` -- the point-source and HEALPix direct sums and their hybrid sum,
  including the parallactic angle, source-centred morphology and polarization
  transport frames they evaluate per time sample;
* ``mmode`` -- its frame certificate and exact-turn time grid, which already
  used this table.

The observability planner, the UVFITS / Measurement Set export (whose LSTs
and phasing pyuvdata computes, and whose read-back verification lets pyuvdata
recompute them), ``read_uvfits`` / ``read_measurement_set``, and the
metadata-only read of a dataset-backed instrument (``instrument.source`` with
``format: uvfits`` or ``measurement_set``) use the same table. That last read
keeps only the telescope, so a dataset whose times lie outside the table is
still accepted there; it never downloads either.

During each of those computations RadioSim installs that table as astropy's
``earth_orientation_table``, sets ``astropy.utils.iers.conf.auto_download`` to
``False`` and ``iers_degraded_accuracy`` to ``"error"``, and restores your
previous values afterwards, also when the computation raises. Astropy's own
choice of table (``IERS_Auto``, which downloads the newest bulletin when its
copy is more than 30 days old) is never consulted, so:

* **No run downloads IERS data**, whatever ``execution.offline`` says and
  whatever your astropy configuration allows. ``execution.offline: true`` holds
  for Earth orientation.
* **The same configuration gives the same visibilities on every machine**
  with the same ``astropy-iers-data``, regardless of the astropy download cache
  or any table you set in your own session.

The table is part of the result
-------------------------------

The ``rime`` arm of ``SimulationResult.solver`` records

* ``iers_table_sha256`` -- the SHA-256 of the table's bytes. It changes the
  numbers, so it is part of ``scientific_sha256``, exactly like the field of
  the same name in an m-mode result. Both solvers record the same digest for
  one installation.
* ``iers_package_version`` -- the installed ``astropy-iers-data`` version. A
  library version is provenance, so it is bound by ``provenance_sha256`` and
  left out of ``scientific_sha256``.

Both fields are written to the HDF5 result (``provenance/solver_json``), to the
summary JSON (``solver``), and into the projection record of UVFITS and
Measurement Set exports.

.. code-block:: python

   from radiosim.core.iers import iers_table_coverage

   result = simulator.run()
   print(result.solver.iers_table_sha256, result.solver.iers_package_version)
   print(iers_table_coverage())   # span, version and digest of the table

Coverage: dates outside the table fail closed
---------------------------------------------

The table holds measured values up to its release date and IERS Bulletin A
predictions for about a year after it. Predicted values are accepted, as
m-mode always accepted them, and the result says whether it used any (see
`Predicted values in a result`_ below). An observation with any sample centre outside the
table -- after its last predicted day, or before 1973 -- is rejected before any
sky loading or solver work, with issue code ``iers_range`` on
``obs_time.start_time``:

.. code-block:: text

   obs_time.start_time: the observation spans 2027-01-01T00:00:00.000 to
   2027-01-01T00:00:01.000 UTC, which is outside the pinned offline IERS
   Earth-orientation table (astropy_iers_data/data/finals2000A.all from
   astropy-iers-data 0.2025.8.25.0.36.58, covering 1973-01-02 through
   2026-08-21 UTC, measured through 2025-08-14 and predicted after; its last
   covered date is 2026-08-21). RadioSim never downloads IERS data. Move
   obs_time inside that span, or install a newer astropy-iers-data (in this
   repository `pixi update astropy-iers-data`; otherwise
   `pip install -U astropy-iers-data`) and run again.

Predicted values in a result
----------------------------

Every result carries an ``earth_orientation`` record. The table flags UT1-UTC
(``UT1Flag``) and polar motion (``PolPMFlag``) in separate columns, so the
record has one entry for each, ``ut1_utc`` and ``polar_motion``, with:

* ``predicted`` -- whether any read used a predicted row;
* ``row_kinds`` -- which kinds of row were read: ``bulletin_b`` (final),
  ``bulletin_a_measured``, ``bulletin_a_predicted``;
* ``first_row_mjd`` and ``last_row_mjd`` -- the first and last row read;
* ``last_unpredicted_row_mjd`` -- the last row before the predictions start.

The record is built from the reads themselves, not from a list of the instants
a solver is expected to read. While :meth:`~radiosim.Simulator.preflight`,
:meth:`~radiosim.Simulator.setup`,
:meth:`~radiosim.Simulator.build_solve_request` and
:meth:`~radiosim.Simulator.run` work, every UT1-UTC and polar-motion
interpolation of the pinned table that the simulator's own code makes is noted
(:class:`radiosim.core.iers.EarthOrientationReads`): the calling thread's, those
of the threads it starts, the work it submits to a thread pool
(``execution.solver.workers``, the m-mode dense-screen pool) and the ``Future``
done callbacks it registers, in whichever thread they run. A pool's own worker
threads belong to no run, whichever run made the pool grow. Reads by other code
running in the same process at the same time -- another thread, a second
``Simulator``, an export of an earlier result -- are not noted. Two simulations
running at once in one process each get the record they would get alone only
when one :func:`radiosim.core.iers.pinned_earth_orientation` is held around both:
the pin sets astropy's process-global table, and two pins that overlap give a
different table, with downloads permitted, and empty records. With one pin
held around both, it was measured on the test documents of
``tests/unit/test_core/test_earth_orientation_use.py``: a run whose own reads
were all measured rows says ``predicted: false`` while another thread reads a
predicted instant throughout, and two simulators in two threads each match
their record made alone. The table is interpolated
linearly between the row at or below an instant and the row above it, so a read
uses a predicted value once its instant lies strictly after the last measured
row. The reads include, for example:

* the sample centres both solvers transform the sky at;
* with ``jones.Q.time_smearing``, the apparent sky motion, read 1 s and 2 s
  either side of each sample centre, so a centre on the last measured row or
  one second before it already uses a predicted row;
* under m-mode, the exposure edges mapped through UT1-UTC and the frame
  certificate, which reads across the whole sidereal cycle, so with an
  ``integration_fraction`` below 1 it reads past the last exposure.

Reads whose values RadioSim discards (pyuvdata's LSTs while a dataset's
metadata is read) are left out. The UVFITS and Measurement Set exports read the
table again after the run; those reads are not in the record, and the exported
files carry the table digest but no predicted flag.

In the table installed today (``astropy-iers-data`` 0.2025.8.25.0.36.58) both
columns turn predicted after the row of 2025-08-14.

The record follows from the table, whose digest is in ``scientific_sha256``,
and from the run's instants and enabled terms, which are in it too, so it is
bound by ``provenance_sha256`` only. It changes no visibility. It is written to
the HDF5 result (``provenance/earth_orientation_json``) and to the summary JSON
(``earth_orientation``).

.. code-block:: python

   result = simulator.run()
   if result.earth_orientation["ut1_utc"]["predicted"]:
       print("UT1-UTC came from IERS predictions up to MJD",
             result.earth_orientation["ut1_utc"]["last_row_mjd"])

A programmatic call that bypasses configuration resolution (a hand-built
``SkySolveRequest``, ``calculate_visibility`` or
``calculate_visibility_healpix``) raises
:class:`radiosim.core.iers.IersCoverageError` with the same message before it
computes anything. The planner raises the same error for a window outside the
table.

Agreement across machines and simulators
----------------------------------------

The pinned table fixes UT1, but the Earth rotation angle computed from it has
a rounding floor of its own. ERFA's ``era00``, which astropy calls inside every
``ICRS -> AltAz`` transform, forms the angle before reducing it to one turn:
about 159 rad at 2025, where neighbouring double-precision numbers are
``L = 2**-45 = 2.84e-14`` rad apart. ``L`` doubles each time that unreduced
angle passes a power of two: ``2**-46`` (1.42e-14 rad) from about 2009-05 to
2019-08, ``2**-45`` from then to about 2039-12, ``2**-44`` after.

Two evaluations that round differently can land one or more lattice steps
apart: the same instant on two builds (the osx-arm64 pyerfa fuses one
multiply-add that the linux-64 build rounds twice), or two instants a few
picoseconds apart. Each step turns the whole sky rigidly about the celestial
pole, which moves the fringe phase of a baseline ``b`` at wavelength ``lambda``
by at most ``2 pi L |b| / lambda``. At 2025 one evaluation is within 5.3e-14 rad
of the exact formula, so two evaluations differ by at most three steps,
8.5e-14 rad. On an 87.6 m baseline at 165 MHz one step moved a 37-antenna,
1000-source benchmark by 2.4e-12 to 2.7e-12 of its largest visibility, at the
time steps where the two machines' rounding differed (13 of 60).

So:

- The same run on the same platform, or two codes calling the same ERFA build
  on bit-identical instants, gives bit-identical angles. Agreement there is
  limited by ordinary float64 rounding (on the same benchmark, run on one
  machine with bit-identical instants: 2.6e-15 of the largest visibility
  against pyuvsim, 9.6e-15 against matvis).
- Between platforms (osx-arm64 against linux-64), or against a simulator that
  computes its own Earth rotation, expect differences up to
  ``|dV| / max|V| <= delta (2 pi |b|max / lambda_min + beam slope) S / max|V|``
  with ``delta`` the three-step bound, ``S`` the summed source flux and the
  beam slope the largest ``|dA/d theta|`` of the power pattern. This is a
  property of double-precision ERFA, not an error in either result; it is
  four orders of magnitude below the uncertainty of UT1 itself.

The derivation and its numerical check against ``erfa.era00`` are in
``tests/support/era_floor.py`` and ``tests/unit/test_era_floor.py``.

Updating the table
------------------

Updating ``astropy-iers-data`` extends the covered span and, for recent dates,
replaces predictions with measurements. It therefore changes visibilities near
the end of the old span and changes ``iers_table_sha256`` -- and with it
``scientific_sha256`` -- for every run. For dates well inside the measured span
the values themselves rarely change, but the fingerprint does, because it
names the table. Treat an ``astropy-iers-data`` update like any other
scientific dependency update.

The locked environments do not all ship the same table: the ``default`` and
``crossval`` environments lock ``astropy-iers-data`` 0.2025.8.25 (predictions
through 2026-08-21) and ``py312`` locks 0.2026.7.13. Every shipped
configuration, the ``radiosim init`` template and the documentation examples
use dates inside both.

Concurrent simulations
----------------------

Astropy keeps its Earth-orientation table and IERS settings per process, so
the pin is per process too. Worker threads that a single run starts see the
pinned table, but two runs started from different threads of one Python
process can interleave the moments at which each installs and restores it.
Run concurrent simulations in separate processes.
