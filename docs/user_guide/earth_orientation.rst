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
m-mode always accepted them. An observation with any sample centre outside the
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

A programmatic call that bypasses configuration resolution (a hand-built
``SkySolveRequest``, ``calculate_visibility`` or
``calculate_visibility_healpix``) raises
:class:`radiosim.core.iers.IersCoverageError` with the same message before it
computes anything. The planner raises the same error for a window outside the
table.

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
