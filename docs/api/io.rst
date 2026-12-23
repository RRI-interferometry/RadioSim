I/O and Configuration API
=========================

Configuration boundaries
------------------------

.. autofunction:: radiosim.io.config.load_config

.. autofunction:: radiosim.io.config_resolution.resolve_config

.. autofunction:: radiosim.io.config.dump_config

``load_config`` and ``resolve_config`` return
``ResolvedConfiguration(runtime, workflow, provenance)``. ``dump_config``
accepts a strict user-input model.

Input models
------------

.. autoclass:: radiosim.io.config.RadioSimConfig
   :members:

.. autoclass:: radiosim.io.instrument_config.InstrumentConfig
   :members:

.. autoclass:: radiosim.io.instrument_config.LayoutFileSourceConfig
   :members:

.. autoclass:: radiosim.io.instrument_config.KnownTelescopeSourceConfig
   :members:

.. autoclass:: radiosim.io.instrument_config.InstrumentLocationConfig
   :members:

.. autoclass:: radiosim.io.instrument_config.AntennaDiameterOverrideConfig
   :members:

.. autoclass:: radiosim.io.instrument_config.AntennaMountOverrideConfig
   :members:

.. autoclass:: radiosim.io.instrument_config.BaselineSelectionConfig
   :members:

.. autoclass:: radiosim.io.instrument_config.LengthTargetsConfig
   :members:

.. autoclass:: radiosim.io.instrument_config.LengthRangesConfig
   :members:

.. autoclass:: radiosim.io.instrument_config.AzimuthRangeConfig
   :members:

.. autoclass:: radiosim.io.config.FrequencyGridConfig
   :members:

.. autoclass:: radiosim.io.noise_config.NoiseConfig
   :members:

.. autoclass:: radiosim.io.noise_config.ReceiverConfig
   :members:

.. autoclass:: radiosim.io.noise_config.ReceiverTableConfig
   :members:

.. autoclass:: radiosim.io.config.ExplicitFrequencyConfig
   :members:

Resolved models
---------------

.. autoclass:: radiosim.core.runtime_config.ResolvedConfiguration
   :members:

.. autoclass:: radiosim.core.runtime_config.ResolvedSimulationConfig
   :members:

YAML loading
------------

.. automodule:: radiosim.io.yaml_loader
   :members:
   :show-inheritance:

Instrument sources
------------------

.. automodule:: radiosim.io.instrument_sources
   :members:
   :undoc-members:
   :show-inheritance:

Versioned HDF5 results
----------------------

``radiosim.visibility`` schema version ``8.0.0`` is the complete,
reconstructable result format.  Its canonical extension is ``.h5``.
The direct APIs are:

.. autofunction:: radiosim.io.hdf5.write_result_hdf5

.. autofunction:: radiosim.io.hdf5.load_result_hdf5

.. autoclass:: radiosim.io.hdf5.HDF5ReadLimits
   :members:

``write_result_hdf5(result, path, *, overwrite=False)`` accepts an exact
:class:`~radiosim.core.result.SimulationResult`.
``load_result_hdf5(path, *, limits=HDF5ReadLimits())`` returns an immutable
:class:`~radiosim.core.result.LoadedSimulationResult`.  A loaded result
contains detached identity and provenance snapshots rather than live
instrument, beam, backend, or Simulator services.

The schema losslessly preserves complex64 or complex128 visibilities in
``time, baseline, frequency, correlation`` order.  The correlation labels are
data, not a constant: a ``linear_xy`` result stores ``XX, XY, YX, YY`` and a
``circular_rl`` result stores ``RR, RL, LR, LL``, always in the row-major
flattening of the 2x2 visibility matrix, so indices ``0`` and ``3`` are the
parallel hands in both bases.  The written ``polarization_basis`` and
``correlations`` are validated against each other on read, and only those two
label tuples in that order are accepted.

The root attribute ``pol_convention`` is ``"sum"`` in every ``8.0.0`` file:
the visibilities satisfy ``XX + YY = I`` (pyuvdata's ``sum`` convention, from
the factor 1/2 of the coherency).  The reader refuses a file without it, with
a message naming it, and a file whose value is anything else.  Only Measurement
Set and UVFITS exports may store ``avg``; see
:ref:`the export convention <export-pol-convention>`.

The schema also stores a ``receptors`` group: the resolved
``output_basis``, the ``receptor_sha256`` fingerprint, and per-antenna
``antenna_number``, ``antenna_name``, ``basis``, ``feed_rotation_rad``, and
``feed_angle_rad`` in canonical instrument antenna order.  A loaded result
therefore reconstructs which receptor produced which correlation.

The schema also preserves flags, weights, two-part UTC sample
centres, integration durations, frequency centres and channel widths,
canonical antenna and baseline identity and geometry, location, phase centre,
and immutable provenance.  Both the scientific fingerprint and the
provenance fingerprint are stored and recomputed on read.  Complex256 is
rejected instead of being silently cast, and a run whose output precision is
``float128`` (the ``extended`` preset) is refused before it is solved when it
names HDF5, Measurement Set or UVFITS as its result format
(:class:`~radiosim.io.result_errors.UnrepresentableResultDtypeError`, from
``Simulator.check_result_format``, ``radiosim validate`` and config mode);
summary JSON, which stores no visibilities, accepts it.

The per-sample time coordinates are stored once each, as the datasets
``coordinates/time/utc_jd1``, ``coordinates/time/utc_jd2`` and
``coordinates/time/integration_time_seconds`` (``float64``, one value per
sample).  The resolved configuration in ``provenance/resolved_config_json``
keeps the time grid's scalar fields (``schema_version``,
``interval_semantics``, ``start_time_iso``, ``duration_seconds``,
``cadence_seconds``) and leaves those three arrays out; the reader puts the
dataset values back before it recomputes ``provenance_sha256``, so the loaded
``resolved_config_snapshot`` equals the in-memory one and an edited time
dataset still fails verification.  An ``8.0.0`` file whose stored resolved
configuration repeats any of the three arrays is refused.  Schema ``5.0.0``
repeated them inside that one JSON string, which the writer's own read-back
limits to ``HDF5ReadLimits.max_single_string_bytes`` (1 MiB), so a run of
about 30,000 samples (30,435 for a two-antenna run at 1 s steps) could not be
published.

Schema ``7.0.0`` adds the required dataset
``provenance/earth_orientation_json``: the result's ``earth_orientation``
record, which says for UT1-UTC and for polar motion separately whether any
read the run made of the pinned IERS table used a Bulletin A prediction, which
kinds of row it read and the last row it read (see
:doc:`../user_guide/earth_orientation`).  UVFITS and Measurement Set exports
carry no such flag, only the table digest.  The record
is bound by ``provenance_sha256`` and verified on read; it is not part of
``scientific_sha256``.  A ``6.0.0`` file is refused with
:class:`~radiosim.io.result_errors.UnsupportedSchemaVersionError`.

Schema ``8.0.0`` adds the required root attribute ``run_id``, the id of the
run that made the result (``SimulationResult.run_id``; see
:doc:`../user_guide/jobs`).  It is in neither fingerprint: it differs on every
run, while two runs of one document from one directory keep both digests.  The
reader checks only that it is a run id; an edit to it is not detected.  A
``7.0.0`` file is refused.

Reading results across RadioSim versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A file carries two different versions, and only one of them is a
compatibility key:

- ``schema_version`` (``8.0.0``) names the on-disk **format**.  A reader
  accepts exactly the format it implements.  An older format is rejected with
  :class:`~radiosim.io.result_errors.UnsupportedSchemaVersionError` and the
  re-run guidance above; a newer ``MAJOR.MINOR.PATCH`` format is rejected with
  the same error, saying the file was written by a newer RadioSim and naming
  the upgrade as the remedy.  The check runs before any other root attribute
  or payload is read.
- ``radiosim_version`` is the **producer**: the RadioSim release the result was
  built under.  It is metadata, not a compatibility key.  It is bound into
  ``provenance_sha256``, and the reader recomputes that digest from the
  version the file records, never from the release installed at read time.  A
  ``8.0.0`` file written by one release therefore loads, bit for bit, under any
  other release that reads ``8.0.0``, while editing the recorded version (or any
  other recorded field) still fails verification with
  :class:`~radiosim.io.result_errors.UnsafeResultInputError`.

The loaded result reports the producer as
``LoadedSimulationResult.radiosim_version``; a live ``SimulationResult``
carries the release it was built under in the same attribute, and the writer
stores that value rather than the release installed when ``save`` is called.
When the producer differs from the installed release,
:func:`~radiosim.io.hdf5.load_result_hdf5` emits a
:class:`~radiosim.io.result_errors.ResultProducerVersionWarning` (a
``UserWarning`` carrying ``producer_version`` and ``installed_version``) and
returns the verified result; it never fails for that reason.  Library versions
recorded in the provenance (the backend's ``numpy_version``, the solver
record's ``iers_package_version``, a BeamFITS beam's ``pyuvdata_version``) are
verified the same way: from the stored values, never from what is installed.

The stored solver record is a strict tagged union with two arms, and the
stored ``solver`` key alone selects which one a reader reconstructs.  A
``rime`` run writes the unchanged six-field snapshot it always wrote.  An
``mmode`` run — ``execution.simulator: mmode`` — writes the
m-mode solver snapshot: the six common fields followed by the m-mode block,
which names
the time-grid, frame and harmonic conventions, the sidereal sample count and
the ``lmax``/``mmax``/``quadrature_nside`` truncation, the quadrature and
truncation policies, the tangent polarization frame, the Stokes ``V`` basis
bridge, the bundled IERS table digest, the frame-certificate digest, the
transform execution policy and the complete truncation-gate record
(``direct_gate``).  That arm's key set is ordered, so it is the one
provenance payload written in its declared order rather than alphabetically,
and a reader that cannot reproduce the order refuses the file rather than
accepting a re-sorted subset.  ``LoadedSimulationResult.solver`` returns the
reconstructed arm — ``MModeSolverResultProvenance`` for an m-mode file — so a
deserialized result is never silently relabelled ``rime``.  Its
``direct_gate`` is the record of the run that wrote the file.  The identities of
the frozen certificate cubes an m-mode *run* carries are outside the stored
snapshot; the deserialized arm refuses them rather than returning a
plausible-looking zero.

An m-mode run's UTC sample centres and integration widths are mapped from its
exact ERA turn grid rather than derived from a cadence, so the reader rebuilds
that grid from the stored arrays instead of re-deriving it.  A direct run keeps
its unchanged strict re-derivation.  The resolved-configuration snapshot's
per-sample arrays are the structured time datasets themselves (see above), and
``provenance_sha256`` binds them.

Publication uses an exclusively created same-directory temporary regular file.
The writer flushes and fsyncs it, closes it, performs a complete read-back,
verifies scientific equality and both fingerprints, then uses atomic
no-clobber or replacement publication and fsyncs the parent directory.  Python
writer APIs never prompt.

The reader treats every file as hostile.  It validates the exact object and
attribute allowlists, links, ranks, shapes, dtypes, byte order, dimension
labels, units, chunks, filters, and :class:`HDF5ReadLimits` before allocating
payloads.  RadioSim-authored text and compact JSON use inspectable fixed-width
UTF-8 datasets: scalar widths are encoded byte widths, array widths are the
maximum encoded element width, and short values use trailing NUL padding only.
VLEN strings, ASCII-tagged text where UTF-8 is required, oversized fixed
items, oversized fixed datasets, and aggregate JSON widths are rejected from
metadata before any value-read API or payload allocation.  After that preflight,
the reader validates padding and strict UTF-8 and parses JSON without dynamic
evaluation.

The legacy unversioned files are rejected because they had unsafe baseline-name
parsing and incomplete scientific fields; there is no legacy reader.  Files
written by the rejected VLEN implementation are also unsafe inputs and
are rejected; there is no VLEN compatibility reader, migration shim, or
fallback.  Schema ``1.0.0`` files predate the receptor group and the
basis-driven correlation labels, and schema ``2.0.0`` files predate the solved
sky components, their element counts, and the per-component solver timings, so
a summed hybrid result cannot be told from a single-component one.  Schema
``3.0.0`` files predate the Jones record, so a run that corrupted its
visibilities with a configured gain or bandpass could not be told from a clean
one.  Schema ``4.0.0`` files declare no Stokes convention (no
``pol_convention`` root attribute).  Schema ``5.0.0`` files repeat the
per-sample time arrays inside ``provenance/resolved_config_json``.  Schema
``6.0.0`` files carry no Earth-orientation record, and schema ``7.0.0`` files
no run id.  All seven are rejected with
``UnsupportedSchemaVersionError`` and none is upgraded in place.  Re-run the
simulation to obtain an ``8.0.0`` file.

The schema stores an **optional** ``jones`` group (added in ``4.0.0``): ``enabled_terms``,
``chain_order``, the per-term resolved configuration as ``term_snapshots_json``,
the resolved antenna mount types as ``mount_types_json``, and the
``jones_sha256`` that enters the scientific fingerprint.  The group is written
only when a run enabled an optional Jones or baseline term, and a file without
it is read as "no optional terms enabled" rather than rejected.  This preserves
the optional group's structural
absence for the current empty optional-term inventory; it does not promise
visibility values from earlier releases or scientific fingerprints.  It is the one
optional group of that kind; every other group except ``noise`` is mandatory,
and a partially present ``jones`` group is rejected like any other allowlist
mismatch.

The schema stores an **optional** ``noise`` group, written only when the run
had a ``noise:`` section: ``record_json`` (the noise record), ``sigma`` (the
``(T, B, F, 4)`` noise standard deviation in Jy, in the weight dtype) and, when
the run stored it, ``noiseless_visibilities``.  A file without the group is read
as a noiseless result.  The reader recomputes ``scientific_sha256`` over the
noisy cube, the record and the sigma, and checks a stored noiseless cube
against the record's ``noiseless_scientific_sha256``.  Adding the group did
not change the schema version (it was added under ``5.0.0``).

The schema records the components in ``provenance/solver_json``
(``components`` and ``component_element_counts``, in the canonical
``point``, ``healpix`` order) and their wall times in
``provenance/performance_json`` (``solver_point_seconds`` and
``solver_healpix_seconds``).  The reader validates both records against the
canonical dataclass field sets, bounds the component list, and cross-checks the
declared ``sky_representation`` against the embedded resolved configuration,
all before any science payload is allocated.  Component names and counts are
deterministic and enter the scientific fingerprint; the timings are not and do
not.

The legacy unsafe HDF5 function pair was removed immediately with no
compatibility aliases.  High-level ``Simulator.save`` dispatches this writer
only for ``ResultFormat.HDF5``.

Truthful summary JSON
---------------------

.. autofunction:: radiosim.io.summary_json.write_result_summary_json

``ResultFormat.SUMMARY_JSON`` uses the canonical ``.summary.json`` extension
and schema ``radiosim.result-summary`` version ``1.4.0``.  It reports result
shape, dtype, units, fingerprints, the producer ``result.radiosim_version`` that
``provenance_sha256`` binds (the result's own value, not the release installed
when the summary is written), flags/weights summaries, canonical axes,
detached identity/provenance snapshots, the ``earth_orientation`` record
(added in ``1.4.0``), performance, and history.  Its
``correlation`` block names the exact labels and the resolved
``polarization_basis``, and its bounded ``receptors`` block reports
``output_basis``, ``receptor_sha256``, ``native_basis_counts``, and the sorted
``distinct_feed_rotations_deg``.  Per-antenna receptor rows are deliberately
absent; the complete set lives in the HDF5 ``receptors`` group.  It
explicitly excludes visibility samples, full flags and weights, full
coordinates, and antenna/baseline geometry.  The complete UTF-8 payload is
limited to 16 MiB before filesystem mutation and uses the atomic regular-file
publication policy.  It has no reader and cannot reconstruct a result; HDF5 is
the complete reconstructable RadioSim format.

Standard visibility exchange
----------------------------

Measurement Set and UVFITS exports use one shared projection of an exact
``SimulationResult`` and return an immutable ``StandardVisibilityData`` from
their readers.  Neither reader reconstructs a native ``SimulationResult`` or
``LoadedSimulationResult``.  The projection preserves the canonical time-major,
baseline-inner layout and explicitly maps the result's own correlation labels —
``XX, XY, YX, YY`` for ``linear_xy`` or ``RR, RL, LR, LL`` for ``circular_rl`` —
into each file's standard ordering.  It derives the ICRS first-time zenith from
the first two-part UTC centre, phases exactly once before writing (the stored
data are ``conj(V) * exp(+2*pi*i*(b_up - w)*nu/c)``, or ``conj(V)`` for a tracked
phase centre), records both
source fingerprints, the resolved ``polarization_basis``, the
``receptor_sha256``, and the original zenith-drift semantics in HISTORY, and
never mutates the source result.

The ``uvw``, the sidereal times and the phasing are RadioSim's own, evaluated at
each sample's two-part UTC instant: ``w`` points to the apparent phase centre and
``v`` along the exact image of the phase frame's north.  pyuvdata measures that
north along a 1 degree chord, so ``UVData.phase`` applied again turns ``u`` and
``v`` about ``w`` (by 1.2e-5 rad at declination -31 degrees, 8.4e-5 at 69 and
2e-2 at 89, each measured over one observation) without changing a visibility.
When it loads a file whose phase centre is near a pole, or with very long
baselines, pyuvdata warns that "the uvw_array does not match the expected
values": that message compares the file with the chord.  RadioSim's readers
compare ``w`` and the length of ``(u, v)`` instead.

A run with ``jones.Q`` is smeared as by a correlator that removed the delay of
the run's own phase centre: the fixed local zenith at every sample, or the tracked
centre.  The file is phased to one sidereal centre either way, and its samples
cannot show which delay the correlator removed, so a smeared file states it in one
HISTORY line, for example ``smearing=bandwidth+time;
correlator_delay_reference=local_zenith_at_each_sample;residual_delay=b.(s-z)/c``
(one line, no space), and in the ``smearing`` field of the projection record.  The
JSON summary has the same record as ``jones.smearing``; an HDF5 result holds the
``Q`` settings and the phase centre it follows from.  A file without the line was
computed without smearing.  Compare a drift file with a simulator that smears about
zero delay, or about the file's phase centre, only after allowing for that
difference.

.. autofunction:: radiosim.io.standard_visibility.smearing_convention

Polarization mapping
^^^^^^^^^^^^^^^^^^^^

One shared table, ``radiosim.core.polarization_basis``, owns every label and
code for both bases.  No writer or reader hard-codes a second copy; the
format-specific maps are derived from it.

.. list-table::
   :header-rows: 1
   :widths: 32 34 34

   * - Surface
     - ``linear_xy``
     - ``circular_rl``
   * - In-memory labels
     - ``XX, XY, YX, YY``
     - ``RR, RL, LR, LL``
   * - Canonical AIPS codes
     - ``-5, -7, -8, -6``
     - ``-1, -3, -4, -2``
   * - UVFITS stored axis order
     - ``-5, -6, -7, -8``
     - ``-1, -2, -3, -4``
   * - pyuvdata ``feed_array``
     - ``x, y``
     - ``r, l``
   * - Measurement Set ``CORR_TYPE``
     - casacore ``Stokes`` 9-12
     - casacore ``Stokes`` 5-8

The canonical order is the row-major flattening of the 2x2 visibility matrix,
which is what a freshly written Measurement Set's ``POLARIZATION`` table
contains because pyuvdata preserves the order it is handed.  A UVFITS file
stores its polarization axis in descending code order instead, and pyuvdata's
Measurement Set reader canonicalizes ``polarization_array`` into that same
descending order on read-back.  The two orders must not be confused.

``feed_array`` names the output-basis feeds of every antenna, and
``feed_angle`` and ``mount_type`` hold each antenna's feed angles and the
pyuvdata mount convention of the receptors the solver simulated
(:func:`radiosim.io.standard_visibility.exported_feeds`; see
:ref:`feed angles and mounts <export-feed-metadata>`).  An unrotated linear pair
has feed angles ``(pi/2, 0)`` and an unrotated circular pair ``(0, 0)``; a
linear ``x_north`` file swaps them.  Because pyuvdata does not
cross-validate ``feed_array`` against ``polarization_array``, RadioSim enforces
that coupling itself and rejects an input whose declared feeds disagree with its
polarization axis.  Readers accept exactly the two label tuples above, in
exactly those orders; a reordering is rejected rather than permuted, because the
correlation axis order is part of the contract.

.. autoclass:: radiosim.io.standard_visibility.StandardVisibilityData
   :members:

.. autoclass:: radiosim.io.standard_visibility.ProjectedPhaseCenter
   :members:

.. autoclass:: radiosim.io.standard_visibility.StandardReadLimits
   :members:

Measurement Set
^^^^^^^^^^^^^^^

.. autofunction:: radiosim.io.measurement_set.write_measurement_set

.. autofunction:: radiosim.io.measurement_set.read_measurement_set

Both writers require ``export_pol_convention``, ``"sum"`` or ``"avg"``.
``"sum"`` stores the visibilities as computed (``I = XX + YY``); ``"avg"``
stores every correlation multiplied by exactly 2 (``I = (XX + YY) / 2``, the
convention CASA forms Stokes I with).  The file declares the choice through
pyuvdata's ``pol_convention``: the Measurement Set main-table keyword
``pyuvdata_polconv``, or the UVFITS header keyword ``POLCONV``.  Both readers
require it, refuse a file without it, and divide an ``"avg"`` file by 2, so
``StandardVisibilityData.visibilities`` always hold the ``sum`` convention, and
``StandardVisibilityData.export_pol_convention`` names what the file declared.
See :ref:`the export convention <export-pol-convention>`.

Both writers also require ``export_feed_label_order`` for linear feeds,
``"x_east"`` or ``"x_north"``, and refuse it for circular feeds.  Both readers
require it in a linear file's record and undo ``"x_north"``, so
``StandardVisibilityData.visibilities`` hold RadioSim's ``x_east`` labels and
``StandardVisibilityData.export_feed_label_order`` names the file's order.
See :ref:`feed angles and mounts <export-feed-metadata>`.

.. autofunction:: radiosim.io.standard_visibility.exported_feeds

Measurement Set support is loaded only for a requested operation.  Its
optional dependencies, pyuvdata and python-casacore, are in the Pixi
environment of the repository (``pixi install``).  DATA storage is
complex64: complex64 input is retained within the documented tolerance, while
complex128 input is explicitly converted and recorded as lossy in HISTORY.
The writer passes ``force_phase=False`` and publishes a verified sibling
temporary directory with atomic no-replace or directory exchange.  Readers
inspect metadata and enforce ``StandardReadLimits`` before loading science
arrays.  Arbitrary canonical selected-baseline subsets, autos, crosses, and
explicit per-channel widths use the same standard projection.  The former
generic Measurement Set surface and its availability booleans are removed.

UVFITS
^^^^^^

.. autofunction:: radiosim.io.uvfits.write_uvfits

.. autofunction:: radiosim.io.uvfits.read_uvfits

UVFITS stores the visibilities at the stated ``uvfits_precision``
(``float32`` or ``float64``, required for a complex128 result; a complex64
result is stored in ``float32`` unless ``float64`` is given) and writes the
antenna numbers as they are (``uvfits_antenna_numbers="keep"``) or each plus 1
(``"add_one"``), a choice required when the numbers include 0.  It accepts
any number of antennas, numbered 0 to 16777216, and requires a regular
spectral grid whose equal channel width matches the channel spacing.  Unsupported results
are rejected before optional dependencies or filesystem mutation; use HDF5 or
Measurement Set instead.  UVFITS is not lossless for arbitrary nonuniform
channels, complex256, the original time-varying AltAz phase, the complete
configuration tree, or provenance beyond bounded HISTORY records.

The writer uses a fresh sibling regular file, passes ``force_phase=False``,
performs a complete read-back, and then uses the regular-file atomic
publication contract.  The reader validates FITS random-group and antenna
table headers before pyuvdata data allocation and then returns only validated
``StandardVisibilityData``.

``Simulator.save`` dispatches these writers only for ``ResultFormat.MS`` and
``ResultFormat.UVFITS``.  Standard-format optional dependencies stay lazy, and
the atomic writers never prompt.

Owned CLI workflow transaction
------------------------------

Config-mode CLI output is one staged run directory containing
``manifest.json``, ``resolved-config.yaml``, optional ``simulation.log``, and
the selected result artifact.  The strict
``radiosim.workflow-manifest.v1`` manifest lists sorted safe relative paths and
SHA-256 hashes.  A nonempty run is replaceable only when that manifest validates
the exact contained artifacts; malformed, traversing, linked, aliased, or
unlisted content never authorizes replacement.

``collision_policy`` is exactly ``error``, ``replace``, ``suffix``, or
``prompt``.  Prompting occurs only for a valid owned run on a TTY and before
simulation or filesystem mutation.  Python and direct ``simulate`` never
prompt.  The CLI writes, verifies, closes, hashes, and fsyncs staging before one
atomic directory publish.  Failure before publication removes staging and
preserves the old run.  Configured plots are rendered into the same staged
directory with browser presentation disabled, recorded in the ownership
manifest, and opened from their published paths only after the atomic publish
succeeds.
