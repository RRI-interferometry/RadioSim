Configuration Support Matrix
============================

All public configuration sources use the same strict resolver.

Entry points
------------

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Entry point
     - Input
     - Result
   * - ``load_config(path)``
     - YAML with paths based at its parent
     - Resolved runtime, workflow, and provenance
   * - ``resolve_config(config, source=...)``
     - Mapping or ``RadioSimConfig`` with source context
     - The same resolved bundle
   * - ``Simulator(resolved)``
     - ``ResolvedSimulationConfig`` only
     - Runtime object without workflow state
   * - ``Simulator.from_yaml(path)``
     - YAML document
     - Simulator through the common resolver
   * - ``Simulator.from_config(model, base_dir=...)``
     - Strict input model
     - Simulator through the common resolver
   * - ``Simulator.from_mapping(data, base_dir=...)``
     - Python mapping
     - Simulator through the common resolver
   * - ``Simulator.from_parameters(...)``
     - Typed instrument, typed baseline selection, and scientific values
     - Simulator with explicit-Hz frequency input
   * - ``radiosim validate``
     - YAML document
     - Resolution, the data-free setup checks of ``Simulator.preflight()``,
       and the workflow output settings (with the UVFITS limits on the
       channels and the resolved antennas), plus a list of what a run still
       builds or loads; no sky load, beam-data read, beam-evaluator build,
       backend, network, or output work
   * - ``Simulator.preflight()``
     - A constructed Simulator
     - ``PreflightReport``: the setup steps that need no data, run through
       the same functions ``setup()`` uses, with their failures, the checks
       a failure withheld, the checks deferred because only setup reads the
       instrument source, and what a run still builds or loads
   * - ``Simulator.check_result_format(format)``
     - A constructed Simulator and a ``ResultFormat``
     - Nothing, or the refusal ``save()`` would raise for this instrument,
       frequency axis and the export choices given (``export_pol_convention``
       for MS and UVFITS, and ``export_feed_label_order`` for their linear
       feeds); resolves the instrument and receptors and runs nothing

Scientific ownership
--------------------

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Section
     - Active behavior
   * - ``instrument``
     - One discriminated source resolves canonical identities, positions,
       location, diameters, and deterministic provenance
   * - ``baseline_selection``
     - Typed correlation, length-target/range, and axial-azimuth filtering
   * - ``beams``
     - ``analytic``, ``shared_fits``, ``per_antenna_fits``, and ``mixed`` all
       resolve and run through one canonical Simulator beam system
   * - ``receptors``
     - Linear or circular two-feed receptors per antenna, static
       ``feed_rotation_deg``, and one resolved array-wide ``output_basis`` that
       names the reported correlation labels
   * - ``sky_model``
     - Strict source requests for point or HEALPix preparation
   * - ``obs_time`` / ``obs_frequency``
     - Canonical UTC sample centers and exposures, exact frequency centers,
       and required positive channel widths
   * - ``visibility``
     - Point-source, HEALPix, or summed ``hybrid`` direct sum
   * - ``jones``
     - One optional block per enabled term — ``G``, ``B``, ``Rc``, ``Kd``,
       ``X``, ``D``, ``P``, ``Z``, ``T``, ``M``, ``Q`` — applied in the
       canonical chain order regardless of key order; absence selects the
       current empty optional-term inventory while the always-present factors
       remain active
   * - ``execution``
     - Backend, precision, RIME simulator, and offline policy
   * - ``workflow``
     - CLI-only saving, logging, plotting, prompting, and browser policy

Instrument source support
-------------------------

``layout_file`` supports ``radiosim``, ``casa_loc``, ``measurement_set``,
``uvfits``, and ``mwa_metafits``; ``mwa_metafits`` requires
``antenna_numbering`` (``tile``, ``correlator_input`` or ``tile_rank``) and
``tile_height`` (``height_code`` or ``local_up``). The formats that record no
mount (``radiosim``, ``casa_loc``, ``mwa_metafits``) accept ``mount_type`` and
``mount_overrides``.
``known_telescope`` uses a named registry source with an explicit
offline/network policy. It is a source kind, not a file format. See
:doc:`instrument_resolution`.

Feature boundaries
------------------

Heterogeneous positive antenna diameters are used by both point and HEALPix
visibility paths. Observability selects the same canonical beam evaluator and
requires an explicit reference antenna for scientifically heterogeneous
assignments.

Receptor and polarization-basis physics is implemented for ideal orthogonal
two-feed receptors: the receptor-configuration term ``C`` and the
basis-transform term ``H`` are substantive, both bases run end to end, and the
resolved basis names the correlation labels in memory, in HDF5, in the summary
JSON, in Measurement Set and UVFITS exports, and in every renderer. An antenna
may instead declare a general pair of feeds (two polarization ellipses, not
necessarily orthogonal) or a single feed, and either may be tabulated against
frequency (``frequency_table``); ``C`` is then the declared responses, not
necessarily unitary, ``H`` is the identity, and the products keep the declared
labels. Those three forms run under ``rime`` and are written to HDF5 and the
summary JSON; the pyuvdata exports (``UVData``, UVFITS, Measurement Set) and
``mmode`` refuse them, and ``D`` and ``X`` refuse a run with a single-feed
antenna. Polarization
leakage (``D``), gains (``G``) and bandpass (``B``) are implemented too,
together with cable reflection (``Rc``), instrumental delay (``Kd``),
cross-hand phase and delay (``X``), troposphere (``T``), ionosphere (``Z``),
and the two baseline-dependent terms ``M`` and ``Q``; all of them are
configured under ``jones``, supported by ``rime``, and documented in
:doc:`jones_terms`. The receptor frame (the ``P`` slot: ``celestial``,
``az_za`` or ``ludwig3``) is set by ``receptors.frame``; both solvers support
all three and reject an omitted frame where it changes the result (under
``mmode``, ``celestial`` and ``az_za`` need a larger ``lmax`` the closer a source
comes to the pole or the zenith, see :ref:`what converges <mmode-singular-bases>`). Antennas with more than two feeds
and a receptor response that changes with time (apart from the ``P`` rotation
the frame and mount give) are not implemented. BeamFITS files holding power
beams, HEALPix or orthoslant grids, phased-array beams or three vector
components are refused, each with its reason.
The phase centre is the zenith-drift default or a tracked RA/Dec
(``visibility.phase_center``, ``rime`` only); every export writes the run's own
centre, and a Measurement Set refuses an ``fk5`` centre at an equinox other
than J2000.0. Worker policy is configurable through ``execution.sky_loading``
and ``execution.solver``.

The registered ``mmode`` forward model supports point, Gaussian, HEALPix and
hybrid skies, every point spectrum the ``rime`` solver evaluates (power law,
piecewise power law, sampled per-channel Stokes tables, log-polynomial and
ordinary-polynomial (BBS ``LogarithmicSI=false``) spectra, with validity
bounds, polarization tables and a rotation measure), scalar beams (aperture
physics included), full-efield beams (``short_dipole`` and BeamFITS under
``uvbeam_peak_common_v1``), squint, pointing offsets, the three receptor frames,
and every Jones term fixed to the antennas or to the ground. At ``run()``,
after setup but before solver computation,
``UnsupportedConfigError`` rejects a Jones term that changes with time, an
offset reflector, malformed source shapes, and Gaussian
sources too extended for their tangent plane. See
:doc:`configuration` for the exact issue codes. Use ``rime`` for these inputs,
except a malformed source shape, which needs correcting. The gate then
measures every published cell against the direct sum and refuses, with
``MModeTruncationGateFailed``, a run whose difference is larger than the required
``execution.mmode.deficit_tolerance`` allows. Polarized ``celestial`` and ``az_za``
runs need a larger ``lmax`` the closer a source comes to the pole or the zenith
(:ref:`what converges <mmode-singular-bases>`); ``ludwig3`` and full-efield beams do not.
Sources that rise and set are supported with a difference of several per cent at
a small ``lmax``, and one whose track runs beside the horizon keeps almost half of
its largest visibility unresolved (:ref:`sources near and across the horizon
<mmode-horizon-sources>`). HEALPix maps follow the same rule pixel by pixel.

Receptor support by mode
------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 22 44

   * - Declaration
     - Resolved ``output_basis``
     - Reported correlations
   * - omitted section, or ``basis: linear`` with ``output_basis: auto``
     - ``linear_xy``
     - ``XX, XY, YX, YY``
   * - ``basis: circular`` with ``output_basis: auto``
     - ``circular_rl``
     - ``RR, RL, LR, LL``
   * - any array with ``output_basis: linear``
     - ``linear_xy``
     - ``XX, XY, YX, YY``
   * - any array with ``output_basis: circular``
     - ``circular_rl``
     - ``RR, RL, LR, LL``
   * - mixed bases with ``output_basis: auto``
     - rejected
     - ``AmbiguousOutputBasisError`` naming both antenna counts

A non-zero ``feed_rotation_deg`` is the **static** topocentric part of the
receptor orientation for the whole observation. The direction-dependent part is
the receptor frame, ``receptors.frame``, and the two compose: an antenna at
``feed_rotation_deg`` is the receptor at :math:`\chi_p+\beta_p(s)`. The frame
has no default and is required whenever it can change the result (a sky with
Stokes ``Q`` or ``U``, or antennas that would not all be rotated alike); see
:doc:`jones_terms`.

Beam support by stage
---------------------

.. list-table::
   :header-rows: 1
   :widths: 30 20 20 30

   * - Beam declaration
     - Schema
     - Path resolution
     - Simulator runtime
   * - ``analytic``: ``circular_aperture``
     - Supported
     - Supported
     - Supported
   * - ``analytic``: ``rectangular_aperture``,
       ``elliptical_aperture``, ``analytical_illumination``, or
       ``numerical_illumination``
     - Supported
     - Supported
     - Supported
   * - ``analytic``: ``offset_dual_reflector``
     - Supported
     - Supported
     - Supported under ``rime`` for unblocked pairs in geometrical optics
       (:ref:`offset-dual-reflector`); refused under ``mmode``
   * - ``shared_fits``
     - Supported
     - Supported
     - Supported within the accepted scalar or full-efield subset
   * - ``per_antenna_fits``
     - Supported
     - Supported
     - Supported within the accepted scalar or full-efield subset
   * - ``mixed``
     - Supported
     - Supported
     - Supported within the accepted scalar or full-efield subset
   * - ``beams.aperture_physics``
     - Supported
     - Not applicable
     - Supported on the declared circular pupils only; under ``mmode`` a
       central blockage only (support legs and a Zernike surface are refused)
   * - ``beams.surface_error.*.error_beam_diagnostic``
     - Supported
     - Not applicable
     - Supported on an unobstructed circular pupil only
   * - ``beams.squint``
     - Supported
     - Not applicable
     - Supported on ``analytic`` beams only

``beams.aperture_physics`` composes a central blockage, support-leg shadows and
a deterministic real unit-RMS disk Zernike surface height inside one normalized
aperture transform. It is accepted only where the design declares an exact
compact aperture-plane profile: ``circular_aperture`` with a ``uniform``,
``parabolic`` or ``parabolic_squared`` taper, and ``analytical_illumination``
with a ``parabolic`` or ``parabolic_squared`` taper profile. Gaussian, cosine
and numerical illuminations, the rectangular and elliptical families, and every
BeamFITS source are rejected with ``UnsupportedConfigError``.

``beams.squint`` samples the analytic beam at two oppositely
displaced native-feed directions and composes them into a generally full ``E``
following the exact Cotton/Uson arcsine law; see :ref:`stage2-beam-squint`. It
is accepted only when the resolved beams mode is ``analytic`` — every
``shared_fits``, ``per_antenna_fits``, and ``mixed`` document carrying a
squint block is rejected with ``UnsupportedConfigError`` before any
antenna-reference matching, because a measured BeamFITS pattern may already
contain the physical feed displacement and the accepted scalar subset carries
no metadata by which RadioSim could prove it does not.

``beams.beam.normalization`` selects which subset of
a BeamFITS file is read. The default ``peak`` is the scalar subset,
whose evaluated response is one complex voltage on the diagonal of ``E``.
``uvbeam_peak_common_v1`` is the full-efield subset: the file's
complete complex ``data_array`` is converted by the frozen constant matrix
``M = [[0, 1], [-1, 0]]`` into the chain's own sky tangent pair and factorized
against the antenna's own resolved receptor, so ``E`` is a generally full 2x2
matrix; see
:ref:`stage3-full-efield`. The literal names an accepted interpretation of the
committed bytes rather than a normalizing operation, and the two subsets are
different readings of the same ``beam_type: efield`` file rather than a strict
widening of one another. A phased-array antenna response, a station or
array-factor model, mutual coupling between elements, and near-field or
Fresnel-regime behaviour all remain unimplemented.

The nested ``error_beam_diagnostic`` declaration is validated, resolved and
fingerprinted, and it is deliberately *not* a Jones voltage: it can never change
a cross-baseline visibility. Its ensemble-power record is read through
``BeamSystem.evaluate_ruze_power_diagnostic``. Version 1 requires an
*unobstructed* pupil: attaching it to an antenna whose aperture physics declares
a blockage is refused with ``UnsupportedConfigError`` and issue code
``beam.ruze_power_diagnostic.unsupported_obstruction``, because the paired
region of two shifted copies of the support mask needs boundary and topology
families this version does not freeze. Nothing else is refused -- the coherent
``surface_error`` loss and the blockage mask in ``E`` keep their accepted
behaviour.

FITS path validation checks and records sources but does not read BeamFITS
content. ``Simulator.setup`` resolves canonical antenna references, loads and
validates the accepted subset named by the source's ``normalization`` literal,
and publishes state atomically. This does not imply arbitrary BeamFITS variants,
GPU interpolation, automatic NSIDE mutation, or resampling support.

NumPy is the deterministic backend default. Selecting ``jax``, ``dask``, or
``auto`` does not put the whole workflow on an accelerator: one GPU has been
measured (:doc:`backends`), with host-side stages around the device work. ``numba``
is no longer a selectable value.

Output boundary
---------------

``Simulator.save`` accepts an exact final artifact path and a typed
``ResultFormat`` for HDF5, summary JSON, Measurement Set, or UVFITS. All four
accept either solver arm: a direct ``rime`` run and an ``execution.simulator:
mmode`` run publish the same ``(time, baseline, frequency, correlation)`` cube
in the same four correlation labels, and the writers differ only in the solver
provenance they carry.  HDF5 preserves the complete tagged m-mode snapshot and
reconstructs it on read; summary JSON publishes the same snapshot as bounded
metadata, together with the ERA-derived exposure rule and the extremes of the
synthesized integration widths, which for an m-mode grid are not one repeated
cadence; UVFITS and Measurement Set carry HISTORY lines naming the m-mode,
time-grid, frame, harmonic and Stokes-``V``-bridge conventions beside the
projection record.  All five paths publish the same synthesized UTC sample
centres and integration widths.

The formats do not share one visibility sign convention.  In memory, HDF5, and
summary JSON keep RadioSim's internal convention,
``V_pq = sum_s J_p B J_q^H exp(-2*pi*i*(u*l + v*m + w*(n - 1)))`` with
``(u, v, w) = (x_q - x_p) / lambda`` in local ENU: a fixed-zenith reference and
an ``exp(+i*omega*t)`` time convention.  UVFITS and Measurement Set hold
pyuvdata's convention: the writer stores
``conj(V) * exp(+2*pi*i*b_up*nu/c)`` per baseline and channel -- pyuvdata's
unprojected ``exp(+2*pi*i*(x_2 - x_1).s/lambda)`` with the full ``w*n`` term --
and pyuvdata then phases it to the ICRS zenith of the first time sample, so a
source at that phase centre has zero phase in the file.  Correlation labels
and the physical sign of Stokes ``V`` are unchanged by the mapping.  The
``visibility_convention=`` HISTORY line states it in every exported file; see
:doc:`../migration_guide`.

A Measurement Set stores ``complex64`` visibilities whatever precision the run
selected, because the ``DATA`` column is single-precision ``Complex``; UVFITS
stores ``uvfits_precision`` (``float32`` or ``float64``), which a
``complex128`` result must state and a ``complex64`` result may (it is
``float32`` otherwise).  Both exports map and phase the cube in
``complex128``, and a cube stored as ``complex64`` is rounded once, after
phasing, so each stored real and imaginary part is the binary32 value nearest
to the ``complex128`` phased value (ties to even).  For a part of magnitude
``2**-126`` (``1.2e-38``) or more that is a relative error of at most
``2**-24`` (``6.0e-8``) of that part's own magnitude; a smaller, subnormal part
has only the absolute bound ``2**-150`` (``7.0e-46``) and can lose all its
digits.  The ``complex128`` phased value itself carries ``float64`` phase
arithmetic, an error of the order of ``2.2e-16 * |V|`` times the phase in
radians, where ``|V|`` is the modulus of the whole visibility.  A part that
close to a rounding midpoint can be rounded the other way from the exact
value, and a part much smaller than ``|V|`` can be stored more than one
binary32 spacing from it.  Measured on polarized Measurement Set exports,
counting parts stored more than half a spacing from the exact value: none of
39,936 parts of a 12-antenna run with baselines up to 814 m (8 times, 8
channels, 101 to 197 MHz), and 7 (the former ``fast`` preset, before its
phase path became ``float64``) and 10 (``standard``, now ``double``) of 24,640 of
a 10-antenna run with baselines up to 39 km (7 times, 8 channels, 1.1 to
2.85 GHz).  The worst of those 17 is 1.65 spacings off, in the ``double``
run: a part of ``9.7e-6`` of the largest ``|V|`` at a phase of ``1.0e5`` rad.
The review of this export measured a part of ``1.1e-5`` of ``|V|`` at
``2.9e4`` rad stored 2.75 spacings off.  The phase uses the ``w`` that pyuvdata and Astropy compute, which
differs slightly between versions: an environment with pyuvdata 3.2.1, Astropy
7.1.0 and NumPy 2.3.2 and one with 3.2.4, 8.0.3 and 2.4.6, given the same
Earth-orientation table, differ in ``w`` by at most ``4.3e-14`` m and
``1.8e-12`` m on those two arrays, which changes 0 of 39,936 and 24 of 24,640
parts of the ``double`` runs after rounding.

A ``complex128`` result exported to UVFITS at ``uvfits_precision: float32``
is rounded the same way.  Measured on a polarized 12-antenna ``double`` run
(78 baselines with the autos, 8 times, 8 channels from 101.3 to 197.2 MHz;
39,936 real and imaginary parts): the ``float32`` file equals the ``float64``
file of the same result rounded to the nearest binary32 value in every part.
The largest difference is half a binary32 spacing, ``5.9e-8`` of the part
(``2**-24`` is ``6.0e-8``), and ``4.5e-8`` of the largest ``|V|`` (RMS
``2.3e-9``).  The file records ``stored_visibility_dtype=complex64`` and
``lossy_visibility_conversion=true``.

On a four-antenna, four-time, four-channel point-source run (10 baselines, six
of them crosses with nonzero ``w``), the stored ``DATA`` of a ``complex128``
run differs from the ``complex128`` phased value by at most ``3.9e-8`` of the largest ``|V|`` in the
cube and by ``6.7e-9`` of it in RMS (unpolarized sky; ``3.3e-8`` and ``4.9e-9``
polarized).  A ``complex128`` Measurement Set export records
``stored_visibility_dtype=complex64`` and ``lossy_visibility_conversion=true``
in HISTORY; use HDF5 or UVFITS to keep the result dtype.  An export always
holds one spectral window, also when the channels are unevenly spaced (which
UVFITS rejects), and the readers reject a file with more than one.

Each export ends its HISTORY with one ``RADIOSIM_PROJECTION_JSON=`` record that
carries the instrument, beam and solver snapshots.  RadioSim's own UVFITS and
Measurement Set readers refuse a HISTORY longer than 16,000 bytes, a bound on
what an untrusted file can make them parse; the formats themselves set no such
limit (pyuvdata, Astropy and python-casacore read back a 1,000,000-byte line
in both formats).  When the record would not fit, the writer shortens it in
this order, keeping each earlier omission, until every reader's count fits:
the instrument and beam snapshots become stubs naming the instrument and its
``instrument_sha256``; the telescope name leaves the instrument stub; the
history lines before RadioSim's own become one
``result_history_omitted=lines:N;sha256:...`` line.  The record then carries
``"provenance_omitted": true``, and every omitted item is in the HDF5 result
(the summary JSON keeps the telescope name, the history and the beam, but not
the antenna table; the stubs' older text says "available in HDF5 or summary
metadata").  Every reader's count is the one checked: UVFITS cuts a line into
72-character cards and its header screen adds a newline per card, and
pyuvdata's readers add their own framing and version line.  A Measurement Set
also keeps to its reader's 1,024 HISTORY rows.  A UVFITS file also keeps to
its header screen's 262,144 bytes, the primary header's first 91 blocks of
2,880 bytes, 3,276 card images of 80 bytes, END included.  At each stage the
writer counts every card image pyuvdata 3.2 writes: the HISTORY cards (a line
takes one card per 72 characters, at least one) and the others (80 to 96 in
the files measured, more for a telescope name over 68 characters, which ``TELESCOP`` and
``INSTRUME`` continue on ``CONTINUE`` cards).  So many short history lines
are stubbed or collapsed rather than refused: on a 3-antenna result,
3,081 one-character lines exported before and 3,082 were refused after the
file was written, while now the full record is kept to 3,079 lines, the stubs
from 3,080, the collapsed history from 3,149, and 20,000 lines export.  The
telescope name is the one run input in the primary header outside HISTORY.
A name for which even one HISTORY card does not fit is refused before the run;
a ``float32`` export of 3 antennas measured: names up to 104,855 characters
export, 104,856 to 106,530 are refused after the run (the HISTORY, whose
record holds snapshots of the run, is known only then) but before any file is
written, and from 106,531 they are refused before the run.

Direct Python and ``simulate`` calls never prompt or suffix. ``simulate`` and config
mode refuse a result format that cannot hold the run before the run; see
:ref:`output-and-result-formats`. Config mode preflights
``collision_policy`` and manifest ownership before runtime, builds the complete
run in sibling staging, and publishes atomically. Summary JSON is explicitly
incomplete metadata; HDF5 is the complete reconstructable result.
``Simulator.plot`` renders the published result into one explicit directory
from the canonical coordinate arrays.  Configured workflow plotting is
preflighted before runtime — only ``plotting_backend: bokeh`` is implemented —
then staged with the run and opened from published paths last.

Retained visualization controls are ``plot_results``, ``open_plots_in_browser``,
``plotting_backend``, and ``visibility_phase_unit`` (exactly ``radians`` or
``degrees``).  Every other visualization input was removed and is rejected with
exact migration text.
