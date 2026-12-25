Changelog
=========

All notable changes to RadioSim are documented here.

[Unreleased]
------------

Added
^^^^^

- **The backends guide has a "GPU types in the homelab" section**: the RTX 3090
  measured again at one later commit (the problems of the first GPU run, up to
  127 antennas, 100 000 sources and HEALPix ``nside`` 64, at ``double`` and
  ``single``, and the ``bench-gpu`` workloads at ``double``), why the GTX 1080 Ti
  could not be measured, and that the Quadro P600 was not tried.
- **``radiosim view``: a self-contained HTML page for a finished run.** It
  reads a result HDF5 file, or a staged run directory after verifying its
  manifest, and writes one page that opens offline (BokehJS inlined, no CDN):
  the run header (fingerprints, solver, ``actual_backend``, precision, the
  noise, m-mode gate and Earth-orientation records, flagged and NaN products),
  a baseline / correlation / channel / time explorer, and every renderer
  ``Simulator.plot()`` offers. ``--context`` is required: ``result_only``, or
  ``rebuild_inputs``, which re-resolves the stored input document, runs setup
  without a solve and draws the observability plan and sky-model plots only if
  the rebuilt configuration and instrument identities equal the stored ones.
  ``--observability-footprint-step`` sets the planner's footprint step for a
  long window (stated on the page). Size limits (``--max-explorer-values``,
  ``--max-renderer-baselines``) are
  printed on the page and any reduction is labelled. The viewer never writes
  into the run directory. ``plot_visibility``, ``plot_heatmaps`` and
  ``plot_modulus_vs_frequency`` now also accept a ``LoadedSimulationResult``;
  their figures for an in-memory result are unchanged (document JSON identical
  before and after on 14 cases), and a loaded result draws the same documents
  as the in-memory result it was saved from. See
  ``docs/user_guide/result_viewer.rst``.

- **Job layer: run ids, status records, ``radiosim runs`` and a finish
  notification** (:doc:`user_guide/jobs`). Every ``Simulator.run()`` gives its
  result a run id (``YYYYMMDDTHHMMSSmmmZ-`` plus 80 random bits in base32;
  ``SimulationResult.run_id``), in neither ``scientific_sha256`` nor
  ``provenance_sha256``. Every CLI run writes a status record
  (``radiosim.run-record.v1``: state, phase, time-step progress, config path and
  hash, host, pid and process start time, output path, error) to
  ``--runs-dir``, ``RADIOSIM_RUNS_DIR`` or ``~/.local/state/radiosim/runs``,
  printed at the start of the run. ``radiosim runs list | show | cancel`` read
  the records, show a record whose process is gone as ``stale``, and cancel a
  run from another terminal with ``SIGTERM``: the direct-sum solvers stop at
  the next time step in every worker, other phases at once, and nothing
  incomplete is published (exit status 130). ``--notify-command`` runs a
  command with the run id, final state and record path when a run ends; its
  failure never changes the run's outcome. ``radiosim.jobs.job()`` gives the
  same from Python. No server, daemon or socket. Measured overhead: 315 ns per
  reported time step.
- **Resume per time block** (:doc:`user_guide/jobs`). ``--checkpoint-every
  SECONDS`` makes a direct-sum (``rime``) run keep checkpoints of its finished
  blocks of time steps in ``<runs directory>/<run id>.partial/`` (atomic writes,
  one ``flock`` per run, removed when the run finishes). ``radiosim runs resume
  RUN_ID`` continues a cancelled, failed, crashed or killed run under the same
  record and run id, and its result is bit-identical to an uninterrupted run:
  cube, flags, weights, noise arrays, ``scientific_sha256`` and
  ``provenance_sha256``. Checkpoints are cut only after a whole kernel block, so
  the batching, the worker partition and every sum are unchanged. A cancel or
  any other exception writes every block that had finished before it was
  observed, whatever the interval, and a resume reuses blocks finished before a
  failure. A stopped run closes its checkpoint, so that no share writes after
  that (a worker that outlived its pass included), and records as
  ``progress.done`` the steps its block files hold; a resume does the same when
  it starts. So the record of a stopped run counts exactly the steps the next
  resume restores. Steps a stopping run could not write (a full disk) are not
  counted; they are named on the terminal and in the record's
  ``resume.unsaved_steps``, beside the run's own error and exit status, until a
  resume moves them to its history. A process killed outright (``kill -9``, a
  power cut) loses, in each share, the steps since its last write and the
  block in progress. A resume is refused, and the refusal names the difference, when any input that enters the
  result differs (document, overrides, input contents, sky arrays, backend and
  device, precision, workers, package version and source bytes, Earth-orientation
  table). A checkpoint file ends with the SHA-256 of all its bytes, so any
  changed byte, in the header or in the payload, is refused and nothing in the
  file is read. Each refusal has its
  own exit status (3 to 9). ``radiosim.jobs.job(checkpoint_every=..., resume=...)``
  gives the same from Python. m-mode runs refuse checkpoints. A run without the
  option is unchanged.
- ``CITATION.cff`` (Citation File Format 1.2.0) for version 0.5.0, with a
  "Citing RadioSim" section in the README and the documentation index.
  ``tests/unit/test_release_metadata.py`` checks its version against
  ``pyproject.toml`` and its ``date-released`` against the changelog.
- **The Earth-rotation-angle floor of a comparison across machines or
  simulators is stated and derived.** ERFA's ``era00`` returns angles on a
  lattice of ``ulp`` of its unreduced angle, ``2**-45 = 2.84e-14`` rad from
  about 2019-08 to 2039-12 (half before, double after), and two evaluations
  that round differently (osx-arm64 against linux-64, or instants a few
  picoseconds apart) can land whole steps apart: at most three at 2025-01-01.
  ``tests/support/era_floor.py`` derives the lattice from the date, the bound
  of one evaluation against the exact formula, and the visibility floor
  ``delta (2 pi |b|max / lambda_min + beam slope) S / max|V|``;
  ``tests/unit/test_era_floor.py`` checks them against ``erfa.era00`` at three
  epochs and reproduces a flip: two UTC instants one float64 unit apart at
  2025-01-01 whose ``era00`` values differ by one step move a 1000-wavelength
  visibility by 1.78e-10, within that step's worst case of 1.79e-10 and 255
  times its float64 floor. :doc:`user_guide/earth_orientation` states the floor
  ("Agreement across machines and simulators"). No tolerance in ``tests/``
  changed: every cross-simulator bound there compares codes in one process on
  one ERFA build and bit-identical instants, where the floor does not enter.
  No digest moved.

- **``execution.jax.device_index``, ``--jax-device-index`` and
  ``SimulationOverrides.jax_device_index``: which device of the named kind
  runs.** The value is the JAX ``id`` of the device (``cuda:1`` is 1). It is
  required with ``device: gpu`` and ``tpu`` (``jax_device_index_required``) and
  refused with ``cpu`` and ``runtime_default`` (``jax_device_index_forbidden``),
  so ``mmode``, which takes only ``cpu``, refuses it too. Validation reads the
  value only and still never imports JAX; an id the machine does not have is
  refused at ``Simulator.setup()`` with ``BackendNotAvailableError`` listing the
  ids it does have, never replaced by another device. ``actual_backend`` names
  the selected device. ``get_backend("jax", device=..., device_index=...)`` and
  ``JAXBackend(device=..., device_index=...)`` take the same rules. Tested
  against mocked lists of several GPUs and TPU cores; no machine with more than
  one GPU has run it. A document without the key keeps its digests.

Changed (m-mode gate v6, dense stages, execution path)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- **m-mode gate ``sci004_two_tier_direct.v6`` decides on the measured error
  (breaking).** Tier 2 of ``v5`` measured the published cube's error at every
  cell against the certificate's direct cube, then passed a run only if that
  error had halved from ``lmax / 4`` to ``lmax``. The halving decided passes and
  said nothing about accuracy: on one crossing source at Dec +45 (three
  antennas, 4 m baselines, short dipole, 50 MHz) ``v5`` passed ``lmax`` 16 at
  0.231 of the largest visibility and refused ``lmax`` 24 at 0.174 (row 87's
  finding D, reproduced on ``90423956``). ``v6`` passes when the measured bound
  is within ``execution.mmode.deficit_tolerance``, so for one document the more
  accurate run is never the refused one. The bound is measured against the
  operational direct sum (the Astropy transforms, ``abs(V0 - O128) + EO``), the
  sum ``rime`` evaluates; the frozen-frame one is recorded beside it. The
  ``lmax / 4`` and ``lmax / 2`` deficits are recorded as a diagnostic.
  Tiers 1a, 1b and 1c are measured, recorded and printed and no longer decide;
  ``recorded_only`` records the bound and decides nothing. The record gains
  ``operational_deficit_max_jy``, ``accuracy_bound_jy`` and ``tier_1a_pass``
  to ``tier_2_pass`` and loses ``deficit_resolved_limit_jy``; ``v5`` records
  are refused on load. The refusal message leads with the bound and the
  tolerance, then gives tier 1c's diagnosis when it failed. The three readings
  (the operational sum, ``recorded_only`` as an explicit "no bound", tiers 1a to
  1c recorded) are the owner's decision of 2026-12-24.
- **m-mode dense stages are compiled on JAX.** The per-``m`` block contraction
  and the exposure synthesis are each one compiled leaf, shared per compile
  scope; the packed axis is zero-padded on a compiling backend so every ``m``
  shares one executable. NumPy and Dask keep their arithmetic bit for bit.
  ``compilation_used`` of an m-mode run on JAX is now ``True``.
- **``Q`` reads the listed delays at the chain's instant in the m-mode
  certificate.** The operational direct cubes evaluated the chain's ``T`` at
  each exposure's centre and ``Q``'s copy of the same delay at the run's first
  sample (5.7e-15 s, 4.1e-7 relative, by the last exposure of a Niell fixture).
  ``rime`` already read both at its sample instant.
- **``execution_path`` reports the Stokes-I point kernel (breaking for
  fingerprints).** A ``rime`` point solve recorded ``"polarized"`` whatever it
  ran; it now records ``"scalar"`` when the point solver took its Stokes-I
  specialization (no non-zero Q, U or V after tabulation), from the predicate
  that chooses the kernel. ``scientific_sha256`` of such runs moves.
- Every m-mode ``scientific_sha256`` moves: ``core/mmode/solver.py``'s bytes are
  hashed into the frame certificate.


Changed
^^^^^^^

- **JAX on a CPU is 1.4 to 6.8 times faster on the ten problems of the
  guide's table, and faster than NumPy on nine of them, with four CPU threads
  against NumPy's one** (backends guide, "JAX on a CPU"). XLA's
  CPU runtime executed the contraction's batched ``2x2`` ``jnp.matmul`` as one
  tiny matrix product per batch element: 15.3 s of a 21.2 s solve with 37
  antennas and 1000 sources. On a CPU device the JAX backend now reports the new
  ``ArrayBackend.elementwise_2x2_contraction``, and its compiled direct-sum
  contraction (not the m-mode dense stages) writes the products out entry by entry in the same association, pads the source
  axis to four sizes per octave instead of a power of two (up to a quarter of
  the computed sources were zeros), and aims at 65536 baseline-cell-source
  triples a call instead of 131072. ``JAXBackend.asarray`` returns an array
  that is already committed to its device with the asked dtype instead of
  converting it again, on a CPU device. Repeated solves on a Ryzen 9 5900X
  with four CPUs: 19.1 to 4.6 s (NumPy 14.3 s) for 37 antennas and 1000
  sources, 14.4 to 2.3 s (NumPy 8.4 s) for HEALPix ``nside: 16``, 0.27 to
  0.19 s (NumPy 0.12 s) for 7 antennas and 100 sources, where JAX-CPU stays
  slower. The ``pixi run bench`` workloads (two antennas, and the rows for the
  newer terms) took 0.59 to 1.07 of their earlier JAX-CPU time and are still
  slower than NumPy, the 128-tile MWA one excepted. At 7 antennas and 1000
  sources the margin is thin and depends on the run: JAX-CPU was slower on one
  CPU thread (1.2 to 1.5 times the NumPy time), for one channel and one time
  step, and in an independent run with a ``jones:`` block on another sky
  (1.21 times); in ours with a ``jones:`` block it took 0.87 to 0.92 of it.
  At 37 antennas over 16 channels and 10 time steps it was faster from 100
  sources up, on four threads and on one (100 sources on a quiet node: 1.14
  to 1.18 s on one thread against NumPy's 1.64 to 1.65 s); with 10 sources
  four threads were level and one slower. One channel of one time step at 37
  antennas was faster only with 1000 sources on four threads and otherwise
  took 1.2 to 2.2 times the NumPy time; an independent run measured the same
  pattern. JAX-CPU cubes were byte-identical before and after on six of ten
  problems and changed in the last bits on four (at most 6.3e-16 of the
  largest visibility); 39 ``double`` documents stay within 6.6e-16 of NumPy,
  inside the ``rtol = 1e-12`` tolerance. The elementwise products alone are
  not bit-identical to XLA's ``dot``: on 44 corpus documents they left the 15
  with diagonal Jones matrices and coherencies byte-identical and moved the
  others by up to 4.4e-16 of the largest visibility at ``double`` and 2.9e-7
  at ``single``. NumPy,
  Dask and GPU arithmetic is unchanged: their kernel keeps ``matmul``, powers
  of two and 131072 triples, and a GPU backend gets a kernel of its own
  (``JAXBackend.compile_scope`` is now the class and the formulation). The
  first call in a process may compile more shapes on a drifting sky, up to
  four times as many.
- **The PERF-001 benchmark records name the call size of their bucket
  rule.** ``radiosim.benchmarks.PERF001_TARGET_KERNEL_PAIRS`` (131072) is
  replaced by ``PERF001_TARGET_KERNEL_PAIRS_BY_BUCKET_POLICY``:
  ``pow2_compiled_v1`` with 131072 triples a call, and the new record policy
  ``quarter_octave_compiled_v1`` with 65536, the JAX-CPU rule. A record's
  production row must carry one of these pairs and source counts that follow
  its rule (``radiosim.core.source_bucketing.kernel_source_count``). The
  memory-scaling record's policy id is now
  ``target_kernel_pairs_<target>_v1`` for the target it ran at, no longer
  always ``target_kernel_pairs_131072_v1``. ``VisibilitySimulator`` and
  ``RIMESimulator.get_memory_estimate`` take a keyword-only ``backend``; the
  RIME estimate then sizes its channel and time blocks and its leaf from the
  solver's own rules for that backend (``None`` keeps the largest of any
  backend, an upper bound). ``Simulator.get_memory_estimate`` passes the run's
  backend and the source count its production rule pads to: for 100 sources,
  112 sources and 65536 triples a leaf on JAX-CPU, 100 and 4096 on NumPy, 100
  and 131072 on Dask, where it reported 128 and 131072 on JAX-CPU and 131072 on
  NumPy. The count is the whole sky's. The solver pads only the sources above
  the horizon and can then batch more channels or time steps together than the
  estimate assumes, so with a horizon cut the estimate is not a bound.
- **``get_backend("jax")`` must name its device.** A bare call, or
  ``device=None``, raises the new ``JAXDeviceRequiredError`` (a ``ValueError``,
  exported from ``radiosim.backends``) naming the four readings ``cpu``,
  ``gpu``, ``tpu`` and ``runtime_default``, before JAX is imported. It used to
  take the JAX runtime's default device silently; ``device="runtime_default"``
  still does, by name. ``device="gpu"`` and ``"tpu"`` (and the
  ``get_backend("gpu")`` / ``get_backend("tpu")`` aliases) also need
  ``device_index``. ``JAXBackend`` now takes keyword-only ``device`` (required)
  and ``device_index``, and an unknown device name raises
  ``JAXDeviceRequiredError`` instead of ``BackendNotAvailableError``.
  ``get_backend("auto")`` is unchanged: NumPy, without importing JAX.
- **``supports_gpu`` is defined in its docstrings and the backends guide:**
  ``True`` only for what was measured end to end on a GPU. No value changed.

- **Config builder page.** ``radiosim config-builder`` writes one static HTML
  file that helps write a YAML document. It works offline from disk and makes
  no network request. The form is compiled from the config models each time
  the page is written: the JSON schema of ``RadioSimConfig``, every
  registered sky-source loader ``kind`` with its typed ``options``, the
  models' own docstrings and refusal messages, and the scalar rules of
  RadioSim's YAML loader. Required choices start unselected, optional blocks
  (Jones terms, ``noise``) are added and removed, and the YAML is shown live
  and can be downloaded. Existing documents can be loaded, from the page or
  through ``--load``, which reads them with RadioSim's own loader. The
  page's structure check names what it does not check; ``radiosim validate``
  stays the authoritative check. Tests run the page's own reader and writer
  on every ``configs/`` example and compare the resolved runtime inputs. A
  test fails when a model gains a field that the form does not show. Guide:
  ``docs/user_guide/config_builder.rst``.

Fixed
^^^^^

- **Correctness: an ``extended`` run with an analytic beam and more than one
  solver worker could carry a binary64-sized error.** The ``float128`` analytic
  beam evaluated its constants and Bessel functions with mpmath inside
  ``mpmath.workdps``, which sets the precision of mpmath's one process-wide
  context. Two workers evaluating a beam at once restored each other's saved
  precision, and one went on at mpmath's default 15 digits. Measured on x86-64,
  with ``execution.solver.workers`` above 1, for point, HEALPix and hybrid
  skies: up to 7.5e-15 of the largest visibility in the affected cells, so the
  cube changed from run to run. The error came at the first overlap of two
  evaluations that did harm, which could fall in any run of a process, not
  only the first: five documents, each run six times in fresh processes with
  two and with three workers, 1287 processes in all; in 317 of them (25 per
  cent) the first run was right and a later one wrong. That overlap usually
  left mpmath's process-wide precision raised, so a second wrong run in one
  process was rare, but it was seen (2 of those 1287). Each evaluation now uses an
  mpmath context of its own, and the evaluations hold one lock, because
  mpmath's caches of constants (pi, ln 2) are shared by every context and grow
  without one; that second race was forced in a probe outside the repository
  but never seen in a run, and the lock changes no value (mpmath is pure Python, so the evaluations took turns under the GIL
  anyway). ``single``, ``mixed`` and ``double`` never reach mpmath (the beam takes
  SciPy and NumPy at those widths), and one-worker ``extended`` cubes keep
  their values bit for bit (their padding bytes, below, change); only the runs
  that carried the error change value. The same race applied to two
  simulations run at once in threads of one process, and to ``mmode`` with a
  static ``turbulent`` screen and ``execution.solver.workers`` above 1: its
  screen quadrature evaluates the beam in a thread pool whenever an exposure
  spans more than one chunk of nodes (on x86-64 the piece integrand digest in
  the certificate ledger then changed from process to process).

- **On x86-64 the fingerprints of an ``extended`` result changed from run to
  run, and its checkpoint could not be resumed in a new process.** There a
  ``float128`` value is the x87 80-bit format in a 16-byte slot; the six
  padding bytes carry no value and hold whatever the memory held before, and
  they entered the result's stored arrays, ``scientific_sha256``,
  ``provenance_sha256``, the checkpoint identity, the aperture-physics topology
  digest and the benchmark harness's input digest and byte comparisons. A
  checkpointed ``extended`` hybrid run built its sky after other work and the
  resume rebuilt it in a fresh process, so ``sky_inputs`` differed and the
  resume was refused. Each of these now zeroes the padding bytes first
  (``radiosim.core.long_double``; which bytes are padding is read from
  ``np.finfo``), and a long-double scalar in the checkpoint identity keeps all
  its bits instead of being rounded to binary64. Measured on linux-64 and
  osx-arm64, Python 3.11 and 3.12: ``single``, ``mixed`` and ``double`` results
  keep both fingerprints and every checkpoint-identity component except the
  package-source digest (``radiosim_source``), and no
  recorded digest moved, because none is of an ``extended`` x86-64 result.
  ``extended`` x86-64 fingerprints change once and are then equal in every
  process (they differed between processes before). Nothing changes where
  ``np.longdouble`` has no padding (macOS on arm64, Windows, Linux on aarch64).
  An ``extended`` checkpoint written on x86-64 before this change will most
  likely be refused at resume; every checkpoint written by an earlier build is
  refused anyway, since the identity binds the package's source bytes. Still
  open: the checkpoint block files of two identical ``extended`` x86-64 runs
  differ byte for byte, since their payloads are written with the padding as
  it was; each file is checked only against its own digest, and a resumed
  result is unaffected, because the restored arrays are canonicalized.

- **Two setups at once could fail on the offset dual-reflector cache.** The
  cache of traced reflector pairs evicts its oldest entry when it holds 16;
  two threads could pick the same entry and the second deletion raised
  ``KeyError``. Look-up, eviction and insertion now happen under one lock, the
  trace itself outside it.

- **A GPU that fails a probe run is refused at setup.** JAX
  0.10.2 with its CUDA 13 plugin (the ``gpu`` environment) lists a GTX 1080 Ti
  (compute capability 6.1) and fails at its first compiled operation (XLA's
  ``ptxas too old``; cuBLAS for a product), so a run on it passed
  ``Simulator.setup()`` and stopped mid-solve. Building a JAX backend on a GPU
  now compiles and runs a small elementwise kernel and a 2x2 product there and
  raises ``BackendNotAvailableError`` if the JAX runtime reports a failure
  (``jax.errors.JaxRuntimeError``), naming the device, its compute capability
  and the first line of the runtime's message. In that line a path that starts
  a word has this machine's environment, home or working directory replaced,
  and other space-free absolute paths that start a word are cut to their last
  component; a path elsewhere in a word is shown as it is, and no other text is
  removed (the
  chained runtime exception keeps its original message); any other
  exception propagates unchanged, and the run is never moved to another device.
  Measured on the GTX 1080 Ti and the RTX 3090 of ``compute04``.
- **``provenance_sha256`` no longer depends on the name of the script that
  starts a run.** With ``execution.sky_loading.executor: auto`` and a diffuse,
  synthetic or file source, the loader record in the result's history named the
  main script or module (``'run.py'``), and the history is hashed, so one
  document gave a different ``provenance_sha256`` from ``run.py``, from
  ``run2.py`` and from the ``radiosim`` command. The record now gives the reason
  for the thread pool without the name, and the log names the script. One name
  still matters: a script called ``ipython.py`` runs the process pool, because
  Python's ``multiprocessing`` takes it for the IPython launcher. The
  ``provenance_sha256`` of every such run changes once; a run without that
  degradation keeps its digest, and no cube or ``scientific_sha256`` changes.
  :doc:`user_guide/sky_models` ("What else changes ``provenance_sha256``")
  lists the launch conditions that are still recorded on purpose.
- **``extended``: brightness factors, Planck prefactors, frequency ratios and
  ``loglog`` logarithms are formed at ``float128``.** Where ``long double`` is
  wider than ``float64`` (x86-64), these scalars were formed in ``float64``
  and then applied to ``float128`` values, so every converted or scaled value
  carried their rounding: the two Rayleigh-Jeans factors (kelvin per jansky,
  jansky per kelvin), the Planck prefactors ``2 h nu^3 Omega / c^2`` and
  ``h nu / k`` (both directions), the ratio of a channel frequency to a
  reference or break frequency in power-law, log-polynomial,
  ordinary-polynomial and piecewise spectra, and the frequency logarithms of
  ``loglog`` resampling. Each is now computed from the exact SI values of
  ``h``, ``k_B`` and ``c`` (decimal strings, never a rounded float) or from the
  exactly converted ``float64`` frequencies, and rounded once at the values'
  width. Measured on x86-64 against a 60-digit evaluation, the largest errors
  fell from ``1.09e-16`` to ``5.3e-20`` (Rayleigh-Jeans factors), from
  ``1.74e-15`` to ``3.1e-19`` (Planck, 857 GHz and 2.725 K), from ``8.4e-17``
  to ``8.7e-20`` (power law and piecewise, index -0.8) and from about
  ``2e-15`` to ``1.3e-18`` (``loglog``); :doc:`user_guide/backends` has the
  cases. ``extended`` results on x86-64 move in their last bits wherever these
  paths run, the HEALPix solver's Rayleigh-Jeans factor included. Values of
  ``float64`` or narrower keep ``float64`` prefactors: ``single``, ``mixed``
  and ``double`` are unchanged bit for bit, and so is ``extended`` on arm64
  macOS, where ``long double`` is ``float64``. ``rayleigh_jeans_factor`` and
  ``rayleigh_jeans_kelvin_per_jansky`` take a required ``dtype`` (the dtype of
  the values the factor multiplies); new helpers ``round_fraction``,
  ``exact_fraction`` and ``prefactor_dtype`` in ``radiosim.core.precision``.
- **``extended`` on Intel macOS: powers keep the ``long double`` width.**
  NumPy's macOS builds evaluate a ``long double`` power as ``pow`` of operands
  rounded to ``float64``, so power-law, log-polynomial and piecewise spectra,
  ``loglog`` resampling, and the edge tapers, cosine feeds and Zernike surfaces
  of analytic beams had only ``float64`` accuracy there. For frequency ratios
  from 0.1 to 10 the relative error was typically ``5e-17`` and reached
  ``4e-16`` in power laws (index -3 to 1) and ``9e-16`` in log-polynomials,
  for 20 000 sources each under Rosetta 2, and wider ratios gave more. The new
  ``radiosim.core.precision.real_power`` forms them at the working width where
  a measurement of NumPy's power shows that it narrows, and is NumPy's ``**``
  everywhere else: results on Linux and on arm64 macOS, and every preset other
  than ``extended``, are unchanged bit for bit.

- A result's ``earth_orientation`` record holds only the run's own reads of the
  pinned IERS table. Reads were noted on the one shared table, so a read made
  at the same time by other code in the process (another thread, a second
  ``Simulator``) entered an open run's record, and a run whose own reads were
  all measured rows could say ``predicted``. A read is now noted to the
  recordings open in the context that made it, carried into the threads,
  ``ThreadPoolExecutor`` work and ``Future`` done callbacks of the run
  (``execution.solver.workers``, the m-mode dense-screen pool); a pool's worker
  threads belong to no run. Two runs at once in one process each get the
  record they get alone when one ``pinned_earth_orientation()`` is held around
  both: the pin sets astropy's process-global table, and two overlapping pins
  give a different table and empty records. A run made alone records what it did before: ``scientific_sha256``,
  ``provenance_sha256`` and the record were byte-identical on five documents
  (rime measured, straddling, straddling with ``solver.workers: 3``,
  ``Q.time_smearing``, and an m-mode run).

- **A failed import or a Ctrl-C during the CLI's deferred imports is reported
  as itself.** ``radiosim simulate`` and ``radiosim --config`` imported
  ``ConfigResolutionError`` inside the same ``try`` as their other deferred
  imports, so when an earlier import there failed, the ``except`` clause raised
  ``UnboundLocalError`` and the real error survived only as its context; a
  Ctrl-C in that window gave the same traceback instead of Click's
  ``Aborted!``. The exception classes are now imported before the ``try``. With
  ``radiosim.api.simulator`` blocked, ``simulate`` now prints ``Simulation
  failed: <the import error>``; config mode prints ``Configuration setup
  failed: <the import error>`` (reachable once ``radiosim.cli.workflow`` is
  loaded, as in a process that has already run a command).
- **The input-lmax line of ``plot_angular_power_spectrum`` is in the legend.**
  The legend was drawn before the ``ell_max_input`` line was added, so the line
  was plotted without a legend entry (measured on a NSIDE 16 map at 150 MHz:
  lines ``150.0 MHz`` and ``input $\ell_{max}$=10``, legend ``150.0 MHz``
  only). The legend is now drawn after it, on every panel.
- **The earth-orientation guide states that concurrent reads enter a run's
  record.** Reads are noted on the one shared IERS table, so a read made at the
  same time by other code in the process (another thread, a second
  ``Simulator``) enters an open run's record: on the test document of
  ``test_earth_orientation_use.py``, a run whose own reads were all measured
  rows reported ``predicted`` while another thread read a predicted instant.
  The guide said "from any thread" without this caveat. The comment in
  ``core/iers.py`` that said no RadioSim path reads ``dX_2000A`` /
  ``dY_2000A`` now says the UVFITS and Measurement Set exports do (6 and 2
  interpolations of each on the ``radiosim init`` template).

- **``BeamSystem.voltage_operator_ceiling`` works for an offset dual reflector
  (row D2).** It raised ``AttributeError`` for an antenna with
  ``beams.model.kind: offset_dual_reflector``, whose evaluator had no
  ``native_operator_ceiling``. It now returns ``1``, a bound proved in the
  evaluator's docstring from ``E = a I - c [[0, 1], [-1, 0]]``: the singular
  values are ``|a -+ i c|``, each a transform of non-negative aperture weights
  over their own sum. On a grid of 2232 visible directions at 100 and 300 MHz
  for three conic pairs and one shaped pair (the test fixtures), the largest
  singular value was 1 + 4.4e-16 (a compensated Gregorian on boresight, where
  the bound is attained) and 0.99911 to 0.99999 for the others. No run path
  changed: the only caller is ``solve_mmode``, and ``Simulator.run()``
  refuses this beam model (``mmode_offset_dual_reflector``) before calling it;
  only a direct ``solve_mmode`` call reaches the ceiling.

- **``mmode_characterization_record`` accepts a run with pointing offsets
  (row D2).** It re-derived the solver's beam groups with a key of its own
  that read ``azimuth_offset_rad`` from every pointing offset, so an
  ``hour_angle_declination`` offset on an equatorial mount raised
  ``AttributeError``, and an ``azimuth_tilt`` offset was refused as an invalid
  beam parameter identity: the solver keys each group by
  ``BeamSystem.response_key``, built from the antenna's body frame. The record
  now rebuilds that same key from the retained assignment and the site
  latitude, for either form. In the scalar m-mode family with the two
  antennas pointed apart (``lmax`` 32, ``quadrature_nside`` 16), both forms now
  give a record with two beam groups. The record, ``scientific_sha256`` and
  ``provenance_sha256`` of the family without an offset did not change (one
  run before and after). Nothing in ``src`` calls this function; ``run()``,
  ``save()`` and the CLI were not affected.

Fixed (older review notes)
^^^^^^^^^^^^^^^^^^^^^^^^^^

- **A refused ``test_sources`` polarization prints its total in full.** The
  message formatted the total polarized fraction with ``.6g``, so
  ``polarization_fraction: 1`` with ``stokes_v_fraction: 1e-7`` was refused
  with "a total polarized fraction of 1, above 1". It now prints
  ``1.000000000000005``, the shortest repr of the value compared.
- **Receptor and dual-reflector guide corrections.** The configuration guide's
  receptor "Boundaries" paragraph still said single feeds, elliptical or
  non-orthogonal pairs and frequency-dependent feeds are rejected, which the
  sections above it had made false; it now names only what is still refused
  (another ``basis`` value, more than two feeds, a receptor that varies with
  time). The ``file_normalization: solid_angle`` text states that one constant
  common to both feeds is RadioSim's reading, not pyuvdata's definition, and the
  ``linear_response`` text says the blend follows the chord between response
  rows (a linear feed tabulated at 0 and 80 degrees is at 17.24 degrees a
  quarter of the way up, where ``linear_angles`` gives 20). The beam-model
  guide marks its physical-optics table as a one-off measurement without
  edge currents or spillover whose script is not in the repository, and the
  shaped-pair density bound as an RMS.

Documentation hosting
^^^^^^^^^^^^^^^^^^^^^

- ``.readthedocs.yaml`` builds the Sphinx documentation on Read the Docs the way
  the CI docs gate does: Sphinx from the locked Pixi ``default`` environment
  (Pixi 0.84.2, the version CI pins), with ``-W --keep-going``, and without the
  ``simulators/`` submodules. The documentation is to be hosted at
  ``https://pyradiosim.readthedocs.io/``, because the project name ``radiosim``
  on Read the Docs belongs to another project; ``pyproject.toml``'s
  ``Documentation`` URL and the README point there.
- ``docs/conf.py`` sets ``html_baseurl`` from ``READTHEDOCS_CANONICAL_URL``, so
  a hosted page carries a ``rel="canonical"`` link to its own version. Local
  and CI builds have no such variable and are unchanged.

Changed
^^^^^^^

- **Breaking (install name):** the distribution is renamed from ``radiosim``
  to ``pyradiosim``, because ``radiosim`` on PyPI belongs to another project.
  The import name, the ``radiosim`` command and the repository keep their
  names. ``importlib.metadata.version("pyradiosim")`` is what a result now
  records as its producer version (read through the new
  ``radiosim.__about__.__distribution__``); the old call would record
  ``unknown`` once the environment is reinstalled under the new name. The
  extra ``all`` is ``pyradiosim[jax,dask,ms,dev,docs]`` and the Pixi editable
  entry is ``pyradiosim``. Measured on 2026-12-23 on macOS arm64 with
  Python 3.11: the built wheel's metadata says ``Name: pyradiosim`` and
  ``Version: 0.5.0``, ``twine check --strict`` passes on the sdist and the
  wheel, and in a fresh virtual environment with that wheel ``import
  radiosim``, ``radiosim --help`` and ``radiosim --version`` work.
- New workflow ``.github/workflows/publish.yml``: a ``v*`` tag builds and
  publishes to PyPI through trusted publishing (no stored token), and a manual
  run publishes to TestPyPI only. Nothing has been uploaded to either index.
- **Breaking (configuration): a FITS beam block must state
  ``angular_interpolation``.** ``bilinear`` was the silent default; a
  ``kind: fits`` block without the field is now refused at validation, and the
  message names both readings (``bilinear``: second order, never beyond the
  neighbouring samples; ``bicubic``: fourth order, can overshoot). Stating
  ``bilinear`` reproduces the earlier results to the bit: for one scalar and one
  full-efield BeamFITS run with the same beam files and run paths, the
  document without the field at ``0490b6f2`` and the document with
  ``bilinear`` give the same ``scientific_sha256`` and ``provenance_sha256``.
  ``docs/user_guide/beam_models.rst`` now says what is interpolated where (real
  and imaginary parts, the azimuth wrap, the zenith, the horizon, between
  frequency samples). New tests: an analytic pattern 3 degrees off the zenith
  sampled at 6 and 3 degrees, where bicubic's error falls by 15 to 18 and
  bilinear's by 4.0 to 4.5 next to the zenith, beside the wrap and in between;
  and three pyuvsim 1.4.0 comparisons under pyuvsim's matching
  ``spline_interp_opts``. A scalar Airy file agrees to 1.0e-14 of the largest
  visibility under either reading. Full-efield files differ by the two
  interpolation errors, since pyuvsim interpolates the stored components:
  crossed dipoles on a 5 degree grid 1.5e-3 (bilinear) and 8.3e-7 (bicubic),
  and ``HERA_NicCST.beamfits`` with RadioSim's zenith row given to pyuvsim too
  5.5e-5 and 8.0e-7 (1.7e-4 and 1.05e-4 against the stock file). pyuvsim's own
  default spline is bicubic.
- **The ``rime`` solvers reuse repeated host-side work, with every result
  unchanged.** Within one solver call, each antenna's 2x2 identity seed is made
  once; a direction-independent Jones term is evaluated once per antenna, and
  again per channel or time step only if it declares it depends on them; a
  product already formed for one antenna is reused by the next in the same
  cell; a beam response is placed on the device once; the sky-to-horizon
  transform is done for many steps in one astropy call; and per-antenna
  horizontal coordinates, ``T``'s slant delay and ``Z``'s slant TEC and rotation
  measure are made once per step instead of once per channel. The new
  ``JonesTermMemo`` (``core/jones/evaluate.py``) and
  ``DirectionBatch.memoized`` carry this. Bit-equal factors are found from host
  bytes only (a NumPy value's own, or the host matrix a term names through the
  new ``JonesTerm.host_value_content``, which ``C`` and ``H`` implement), so a
  device run still makes its single host transfer. m-mode passes no
  ``JonesTermMemo``, but ``Z``, ``T`` and the per-antenna horizontal
  coordinates memoize on the direction batch there too; the m-mode tests pass
  unchanged. The one-step and several-step sky-to-horizon stages now live in
  ``core/host_horizontal.py``, shared by both solvers and the preflights. Every cube of the timed problems kept its SHA-256, and the
  44-document backend corpus stayed bit-identical on NumPy, JAX and Dask
  (``whole_array`` and 4096-byte chunks) on the Ryzen. Measured on an AMD
  Ryzen 9 5900X, one core, 2026-12-23:
  7 antennas and 100 sources took 0.82 of the time on NumPy, 0.34 on JAX-CPU
  and 0.48 on Dask; 7 antennas and 100 000 sources 0.70 on NumPy; 37 antennas
  and 1000 sources 0.93 on NumPy; HEALPix ``nside: 64`` 0.90. 37 antennas and
  1000 sources on JAX-CPU is the exception: on one core it was slower in five
  of six pairs (median 1.10, both versions spreading from 19.5 to 34 s per
  solve), while on eight cores it took 0.85 to 0.90 of the time. See "Effect
  of the host-side reuse" in the backends guide.

[0.5.0] - 2026-12-22
--------------------

Summary
^^^^^^^

This release is large. The entries after this summary describe every change
with its measurements; :doc:`migration_guide` says what to change in a
document. In short:

**Breaking changes.** Many conventions that had a silent default are now
required fields, and a document that leaves one out is refused with a message
naming both readings. Among them: ``obs_time.exposure_rule``,
``time_convention`` on a BeamFITS file with complex samples,
``visibility.gaussian_source_model``, ``visibility.healpix_pixel_measure``,
``visibility.pixel_sum_accuracy``, ``antenna_geometry`` on ``jones.T``,
``jones.Z`` and some receptor frames, the catalogue conventions
(``position_frame``, LoTSS ``source_sizes``, NVSS ``linear_polarization``), the
VizieR host, ``execution.jax.device``, ``execution.dask.chunks``,
``execution.mmode.deficit_tolerance``, and a reading for an unseeded random
sky. Booleans and numbers no longer stand in for each other in a
configuration. HDF5 results move to schema ``7.0.0``. The ``rime`` solver
record now carries the hash of a pinned, offline IERS table, so every ``rime``
``scientific_sha256`` changes. A given seed draws a different synthetic sky.
Several fixes listed below change visibilities.

**New physics.** Thermal noise (the ``noise:`` section): independent,
per-baseline and whole-array covariance models, with RadioSim's own generator
or one that draws OSKAR's noise. The ionosphere gains turbulent screens,
frozen flow, IONEX maps and Faraday rotation derived from the TEC with the
IGRF-14 field. The troposphere can take its zenith delay from surface weather
(Saastamoinen) and its opacity from ITU-R P.676. ``G``, ``B`` and ``Kd`` take
seeded random draws, time models and gain tables. Receptors may be general
feed pairs, single feeds, or tabulated against frequency. Beams add offset
reflectors (linearized and an exact dual-reflector ray trace), the analytic
``short_dipole`` and more full-efield BeamFITS files. Phase centres may be
tracked. ``Q`` can smear the products of two feeds differently.

**Solvers and backends.** The ``mmode`` solver now runs HEALPix and hybrid
skies, every point spectrum the ``rime`` solver evaluates, stationary Jones
terms, squint, pointing offsets, all three receptor frames, sources that rise
and set, a static turbulent ionosphere and the troposphere, under frame model
v2 with a stored truncation-gate record. Under JAX the compiled contraction
takes blocks of channels and time steps, the device is named in the document,
and one NVIDIA GPU (RTX 3090) has been measured end to end: slower than NumPy
on small problems, faster on larger ones, within ``rtol = 1e-12`` at
``double``. The Dask backend computes on Dask arrays. NumPy and Dask sum
sources pairwise in a fixed order. Results record whether predicted
Earth-orientation values were used.

**I/O.** UVFITS and Measurement Set exports have exact geometry and times,
state what CASA reads from them, and take more than 255 antennas. Every
catalogue load states its conventions, survey footprints are known for VLSSr,
LoTSS DR2, GLEAM and MALS, offline runs read cached pygdsm and PySM3 data, and
a saved result verifies against the version that wrote it. New: a guide for
AI agents, a catalogue health check and generated reference material.

**Fixes.** Over a hundred, most of them in the sky loaders, the exports and
the beam models. Some that change visibilities: ``jones.D`` with
``kind: ixr`` now leaks, the ionospheric dispersive phase has the sign of a
phase advance, the Niell mapping function peaks in winter, tapered circular
and elliptical apertures are the transforms of their illumination, squinted
antennas with different feeds no longer share one beam, and ``float128`` sky
arithmetic is no longer rounded to float64.

Changes not grouped by area
^^^^^^^^^^^^^^^^^^^^^^^^^^^

- **``float128`` sky arithmetic is no longer rounded to float64 (rows L1,
  L2).** Under the ``extended`` preset, or any precision whose
  ``sky_model.flux`` or ``sky_model.healpix_maps`` is ``float128``, five paths
  rounded the user's ``float128`` values to float64 without saying so: the
  per-pixel sum of point sources (``np.bincount``, which refuses wider weights;
  the earlier ``TypeError`` fix rounded every weight), the point-to-HEALPix
  conversion's source columns and Planck conversions, the combination's
  accumulators, ``stokes_to_coherency`` (``float128`` in, ``complex128`` out),
  and bright-source subtraction's map buffers and inpainting write-back (a
  ``float128`` map came back with every pixel rounded, including those no fit
  touched). Each now computes in float64 or the input's own wider dtype: sums
  wider than float64 use ``np.add.at`` at their own width in the same index
  order, and inpainting writes back only the pixels it fills. The same holds
  for piecewise spectra and polarization tables evaluated for a map or for
  the direct solver (``tabulated_at``, ``with_explicit_polarization``,
  ``tabulate_source_arrays``, the table's interpolation weight included), maps
  converted to point sources, a Rayleigh-Jeans map given in ``Jy/sr``
  (converted to kelvin at construction: ``8.9e-17`` before, ``1.0e-20`` after,
  with the ``float64`` factor taken as exact), concatenated polarization tables,
  ``nearest`` and ``loglog`` frequency resampling, Q/U and Planck-intensity
  regridding and the catalogue fluxes of catalogue-guided subtraction. In
  each, the stored values are no longer rounded; some factors applied to them
  are still ``float64`` (brightness conversion factors, frequency ratios and
  the frequency logarithms of ``loglog``). Bright-source subtraction's Gaussian fits read the map at float64 (SciPy refuses
  ``float128``; the joint fit of overlapping candidates had raised
  ``TypeError`` on such a map), and so do its candidate detection and ranking,
  so that a ``float128`` ripple below float64 resolution is not a candidate
  (each one was fitted: over 17 minutes at nside 32). ``cubic`` resampling,
  the frame conversion of a HEALPix map and the inpainting fills also stay
  float64; :doc:`user_guide/backends` lists the steps known to still round.
  The wide-weight sum refuses negative pixel indices, as ``np.bincount``
  does, instead of wrapping them to the end. Measured on x86-64
  (compute04, 80-bit ``long double``), three weights of ``1 + 0.4 ulp(1)`` in
  one pixel, against an exact rational sum: relative error ``8.9e-17`` before
  and ``3.6e-20`` after, per-pixel sum, point-to-HEALPix conversion and
  combination alike, with ``healpix_maps: float128``. The coherency of such
  values is now ``complex256``, ``3.6e-20`` from exact. Under the ``extended``
  preset's own float64 maps the sum is now rounded once, not once per weight.
  Results at ``single``, ``mixed`` and ``double`` are unchanged: 22 hashes of
  combined, converted and subtracted maps, coherencies and per-pixel sums,
  over all four presets, are equal to ``main`` (``f4e26a4f``) on macOS arm64
  (where ``extended`` equals ``double``), and on x86-64 the only ones that
  move are ``extended``'s combined and converted maps. The test that pinned
  the float64 rounding of ``bincount`` was rewritten, and the test that
  required ``extended``'s combined map to equal ``double``'s bit for bit now
  checks both against an exact oracle, and still requires equal bits where
  ``long double`` is float64. The three tests that compared the bytes
  of 80-bit values check dtype, shape, values (NaN never equal) and the sign
  of zero instead, everything the bytes checked except padding. The docs now
  say that ``extended`` gives no better visibilities than ``double`` while the
  float64 phase dominates, with row 87's measurement, and the UVFITS writer's
  refusal advice no longer sends a ``complex256`` result to HDF5 or a
  Measurement Set, which refuse it too. The ``epspy`` notes in the clustering
  and extragalactic loader docstrings add that its 200-point transform makes
  ``C_ell`` 13.9 % low at ``ell = 100`` and 21.3 % low at 127 (its own
  transform against a 6000-node quadrature of Mittal et al. eq. 8). The
  ``healpix_pixel_measure`` comment in ``io/config.py`` and ``CLAUDE.md`` now
  say the field is required under both solvers, and the README's limits
  describe the tracked phase centre, the correlated noise models, general and
  single-feed receptors and tabulated feeds, and the BeamFITS files still
  refused. ``configuration_support.rst`` no longer says general feed pairs,
  single-feed antennas and tabulated receptors are missing; it names what
  is: more than two feeds and a receptor response that changes with time.

- **``array_reference`` geometry: the check before a ``rime`` solve, ``per_antenna``
  above the ionosphere shell, and an outward-rounded slant-column bound (queue
  row A8).**

  - ``RIMESimulator.solve`` applies every ``array_reference_tolerance`` (``P``,
    ``T``, ``Z``) over all time samples of every sky component before the first
    component is solved, on the direction batches the two direct-sum solvers
    build (``sphere_exact`` Gaussian nodes included). It follows the run's order
    (time samples, channels, antenna rows, then ``Z``, ``T``, ``P``) and applies
    each ``T`` and ``Z`` elevation floor before the tolerances, as the run does,
    so where only these refusals apply it raises the refusal a single-worker run
    raises first; the tests compare the two texts for point, Gaussian, HEALPix
    and hybrid skies, floors included. A refusal from another term, the beam for
    instance, still comes from the run. The checks inside the solve stay.
  - ``jones.Z`` with ``per_antenna`` refuses at setup an antenna on or above the
    shell, naming it, its height above the shell's sphere and the shell's
    height. Such an antenna used to get a slant column for a crossing behind it
    near the zenith and ``nan`` near the horizon (East 1300 km, ``U = 0``, 100 km
    shell: 566 of 1440 azimuths ``nan`` at 5 deg). The thin-shell column is the
    one crossing of a ray that starts below the shell; a ray from on or above it
    crosses it twice, not at all, or where it starts.
  - For the same reason ``array_reference`` keeps no bound for any direction
    from such an antenna, as before; the refusal now says why, and that
    ``per_antenna`` refuses the antenna too, and no longer advises it.
  - The ``Z`` bound rounds its slant factors outward by ``4 eps (1 + F^2)``. The
    unrounded bound fell short of the exact error in 4 of 1 620 000 random
    directions, by up to 3.8e-8 of the bound, all near the zenith, where the
    bound is a small difference of two factors; next to a ray that grazes the
    shell a ``float64`` factor can also fall short by up to ``0.66 eps F^2``
    (the row A8 verifier's 60-digit comparison). Against the forward ray from
    each antenna, in 50-digit arithmetic, over those 1 620 000 directions
    (shells of 100, 350 and 450 km; antennas 1 um to 1 km under the shell, 0.1
    to 1.5 % of its radius under it, on it, and up to 5 % above it; elevations
    from 0.0006 deg), the rounded bound was never exceeded, the largest ratio of
    error to bound was 1 - 5.7e-14, and every direction from an antenna on or above the shell, whose
    forward ray crossed the shell twice, never, or only from its starting point,
    had no bound. The rounding can refuse a run, under either solver, whose
    tolerance lies within it of the unrounded bound, including a tolerance
    copied from an earlier refusal; the shift is a few ``float64`` roundings of
    the column, so relative to a small bound it can be large.
  - Cubes and ``scientific_sha256`` of accepted runs do not change.

- **JAX against NumPy on the public path for the newer terms, and their
  benchmark rows (queue row 18).**

  - ``tests/unit/test_backends/test_public_path_parity.py`` runs whole
    documents at ``double`` on NumPy and on JAX-CPU, on a point and a HEALPix
    sky, at ``rtol = 1e-12``, ``atol = 0``: gain draws, slot-hold and exact
    Ornstein-Uhlenbeck and squared-exponential fluctuations, a gain table, a
    constant, a static and a drifting turbulent ionosphere, a drifting gradient
    with ``faraday_from_tec``, IONEX, general feed pairs, linear and circular
    single feeds (one beside a dual circular pair), tabulated feeds under all
    three interpolation rules, and the tracked phase centre together with
    draws, a drifting screen and feed pairs. Leaving out any one block of a
    case (``jones``, ``receptors``, ``phase_center``) must move the cube, so a
    block both backends ignore fails. On osx-arm64 the 34 cases differed by at
    most 2.5e-15 elementwise (relative, over non-zero cells); nothing needed a
    fix.
  - ``tests/performance/test_newer_term_benchmarks.py`` adds 13 benchmark rows
    (``pixi run bench``, never gating). One run on an M1 Max under load:
    JAX-CPU was 1.5 to 2.1 times slower than NumPy on every row, Dask 3.7 to
    9.9 times; see "Rows for the newer terms" in the backends guide.
  - The MWA benchmark document now states ``tile_height: height_code``, which
    the bundled ``1101503312_metafits.fits`` needs (``Height_Code`` 1 on every
    row, ``Height`` 377.33 to 378.30 m); without it 11 tests of
    ``test_backend_benchmarks.py`` failed at setup.
  - ``--jax-device`` without ``--backend`` is still refused, and the message now
    says to add ``--backend jax``.

- **Breaking: a JAX document names its device.** ``execution.backend: jax`` now
  requires ``execution.jax.device``: ``cpu``, ``gpu``, ``tpu`` or
  ``runtime_default``. The same document used to compute on the CPU on one
  machine and on the GPU on another, whatever the device JAX defaulted to;
  ``runtime_default`` keeps that reading, the other three are strict.

  - Other spellings: ``SimulationOverrides(jax_device=...)`` and
    ``--jax-device`` (config mode and ``radiosim simulate``). ``execution.jax``
    is refused with any other backend, ``auto`` included, rather than ignored.
  - Validation reads the name only and imports no JAX. An absent device is
    refused at ``Simulator.setup()`` with ``BackendNotAvailableError``, before
    the sky is loaded; the run is never moved to another device.
  - ``simulator: mmode`` accepts only ``cpu``: it computes on NumPy on the host
    whatever backend is selected, so another device would name hardware the
    work never ran on.
  - ``JAXBackend.name``, which results record as ``actual_backend``, names the
    live device: ``jax-cpu-cpu:0`` or ``jax-gpu-cuda:0[NVIDIA GeForce RTX
    3090]``. It used to end in the process default backend, which in a CUDA
    build said ``gpu`` for a ``cpu`` backend. JAX runs' ``provenance_sha256``
    moves; no ``scientific_sha256`` and no pin moved, and documents without
    ``backend: jax`` keep both digests.
  - Measured on the RTX 3090 (``compute04``, 2026-12-16), whole CLI process
    including start-up, sky load and the HDF5 write, three fresh processes per
    run, BLAS pinned to one thread: ``configs/gpu_example.yaml`` (5 antennas,
    HEALPix ``nside: 64``, 17 channels, 10 times) took a median of 8.0 s with
    ``device: gpu`` in the first job and 9.4 to 10.1 s in two later jobs on the
    same idle node (cause not found), against 17.2 s and 16.9 s with
    ``--backend numpy``; the two cubes differ by at most 2.3e-15 of the largest
    visibility. Tests marked ``gpu`` observe
    where the work ran (the devices of the solver's arrays, the CUDA
    allocator's ``num_allocs``) for document, override and CLI selection.
  - ``configs/gpu_example.yaml`` is new.

- Fixed a ``gpu`` test that read the shared GPU memory counter before and after
  an allocation and failed when an earlier test's arrays were freed in between;
  it now measures the release of its own array.

- **Results say whether they used predicted Earth-orientation values (queue
  rows F07, N1, N2).**

  - Every result carries an ``earth_orientation`` record: for UT1-UTC and for
    polar motion separately (the pinned IERS table flags them in separate
    columns), whether any read gave a Bulletin A prediction a nonzero weight,
    which kinds of row were read, the first and last row read and the last row
    before the predictions. The reads are observed on the table itself during
    ``preflight()``, ``setup()``, ``build_solve_request()`` and ``run()``, from
    every thread, so the record covers each path that reads it: the solvers'
    sample centres, ``Q.time_smearing``'s apparent sky motion (2 s either side
    of each centre) and the m-mode frame certificate (the whole sidereal cycle,
    beyond the exposures when ``integration_fraction`` is below 1). Reads whose
    values are discarded (pyuvdata's LSTs while a dataset's metadata is read)
    are left out. In the installed table (``astropy-iers-data``
    0.2025.8.25.0.36.58) both columns turn predicted after the row of
    2025-08-14. The record follows from the table digest, the run's instants and
    its enabled terms, all already in ``scientific_sha256``, so it is bound by
    ``provenance_sha256`` only: every ``provenance_sha256`` moves once, and no
    ``scientific_sha256`` moves because of it. UVFITS and Measurement Set
    exports do not carry it.
  - **Breaking:** HDF5 results move to schema ``7.0.0``, with the required
    dataset ``provenance/earth_orientation_json``; a ``6.0.0`` file is refused
    with the re-run guidance. The summary JSON moves to ``1.4.0`` and gains an
    ``earth_orientation`` block. ``build_simulation_result`` and
    ``build_loaded_simulation_result`` require ``earth_orientation``.
  - m-mode: a turbulent ``Z`` listed in ``jones.Q.bandwidth_delay_terms`` is no
    longer refused. The harmonic path takes the screen's uniform background, but
    ``Q`` kept reading the turbulent column's delay, so the background kernel
    carried the screen's structure and the truncation gate refused the run
    (tier 1c residual 3.9e-4 Jy against a limit of 1.0e-8 Jy, 0.02 TECU rms,
    20 MHz channel, one source 1.5 degrees from the pole, ``lmax`` 16). ``Q``
    now reads the background column too. The same run passes the gate with a
    deficit of 2.64e-4 of the largest visibility, as without ``Q: [Z]``, and lies
    2.64e-4 and 2.26e-4 of it from ``rime`` at samples 0 and 24.
  - A test now fails if ``Q``'s per-product factor is left out of the m-mode
    certificate's integrand ceiling; the ceiling itself is unchanged.
  - Every m-mode ``scientific_sha256`` moves (governed sources).

- **m-mode applies ``Q``'s bandwidth smearing of each product of two feeds
  (checkpoint 2 repair).** With a delay in ``jones.Q.bandwidth_delay_terms`` that
  differs between an antenna's feeds (``Kd`` with unequal feeds, ``Rc``, ``X``),
  ``Q``'s channel average is one factor per native-feed product, and the m-mode
  kernel dropped it, geometric part included: a run returned a cube 22 % of the
  largest visibility away from ``rime`` with the truncation gate passing. The
  kernel now multiplies each native product by the direct solver's own factor,
  then applies ``H``, then ``M``, as ``rime`` does; the constant matrices stop
  at the native feeds in such a run, and the certificate's magnitude ceiling
  takes the factor's bound. Against ``rime`` on the m-mode test fixture the
  horizon-free cube now agrees to 2.4e-6 to 2.5e-6 of the largest visibility
  (unequal ``Kd`` 2.2e-1 before, ``Rc`` 9.4e-2, ``X`` 2.3e-2, a circular
  ``output_basis`` 1.4e-1). ``Q``'s ``T`` and ``Z`` delays are now read at the
  directions the kernel continues those terms to below the elevation floor, so
  ``bandwidth_delay_terms: [T]`` no longer raises ``ValueError`` at a
  quadrature node below the horizon. Every m-mode ``scientific_sha256`` moves
  (governed sources); cubes of runs without such a ``Q`` are bit-identical.

- **Breaking:** an ``execution.simulator: mmode`` document with a HEALPix
  component must state ``visibility.healpix_pixel_measure`` too
  (``healpix_pixel_measure_required``); it used to take an omitted field as
  ``catalogue_flux``. m-mode accepts only ``catalogue_flux`` and still refuses
  ``apparent_brightness``.

- **What the two fingerprints cover (queue row 69, owner item A7).**

  - ``receptor_sha256`` no longer hashes each antenna's ``source`` (the rule that
    chose its receptor) or ``feed_array`` (the labels its basis implies), as the
    result's docstring already said. An override that restates the default now
    keeps ``receptor_sha256`` and ``scientific_sha256``; the resolved
    configuration, which ``provenance_sha256`` binds, still records it. Every
    ``scientific_sha256`` moves once.
  - ``scientifically_equal`` no longer compares the backend, which
    ``scientific_sha256`` never covered: bit-identical NumPy and Dask results are
    now scientifically equal.
  - An m-mode result's gate record (``direct_gate``, with the document's
    ``deficit_tolerance`` and the residuals that decided the run) moved from
    ``scientific_sha256`` to ``provenance_sha256``. Two tolerances that both pass
    give one scientific digest. The governed m-mode sources changed (a docstring
    and the low-elevation advice), so every m-mode digest moves through the
    frame certificate too.
  - A run with ``jones.T`` that the gate refuses at a low elevation is no longer
    told to try ``receptors.frame: ludwig3``; the advice now says that 12.5
    degrees passed at ``lmax`` 56 and 63 and that more modes are not always
    better.
  - Not done: a flag in the result for runs in the predicted part of the IERS
    table (audit item time-coords-F07).

- **Linux and Intel macOS defects found by the hosted CI run of 2026-12-12.**

  - Combining point sources of the ``extended`` precision preset into a HEALPix
    map raised ``TypeError`` on x86-64, where ``float128`` is wider than float64
    and ``np.bincount`` refuses it. The per-source values are now rounded to float64
    before they are summed into pixels. Other presets and arm64 are unchanged.
  - ``SkyRegion`` masks and covers of a coordinate range in NESTED order ended
    the process under healpy 1.18.1 (the version locked for linux-64, Python
    3.11), which throws an uncaught C++ exception in
    ``query_strip(nest=True)``. RadioSim now queries in RING order and renumbers;
    on healpy 1.19.0 the pixels are the same in 1000 random strips.
  - ``get_catalog_columns`` names an HTTP error as ``HTTP status 404 (Not
    Found)`` with astroquery 0.4.11 too, which raises its own error first.
  - Dependencies: ``pysm3>=3.4.1`` (models evaluated in float64) and
    ``pydantic>=2.12.5,<2.13``. The Pydantic bound is a precaution, not a fix
    for a measured failure: the boolean guard rewrites Pydantic's internal core
    schema, which is not a public interface. The ``io`` tests pass on 2.13.4
    too. The lock file moves only ``pysm3``, ``pydantic`` and
    ``pydantic-core``.

- **P, T and Z state whose horizon they use, and the celestial pole is the pole
  of date (breaking).**

  - ``receptors.antenna_geometry`` is required with ``receptors.frame: az_za`` or
    ``ludwig3``, and ``antenna_geometry`` is required in ``jones.T`` and
    ``jones.Z``. ``per_antenna`` takes the parallactic angle, the elevation, the
    slant factor and the latitude at each antenna; ``array_reference`` takes them
    at the array reference position for every antenna, which is what every run did
    before. There is no default.
  - ``array_reference`` needs ``array_reference_tolerance``, the largest error of
    one antenna the document accepts from it: ``frame_angle_rad`` on
    ``receptors``, ``slant_delay_m`` on ``jones.T`` (and ``slant_opacity``, exactly
    when the block has an ``opacity``), ``slant_tec_tecu`` on ``jones.Z``. There is
    no default. The run is refused when the largest error possible for one of its
    antennas, over every azimuth, at the zenith distances it computes, exceeds the
    tolerance. The refusal names the antenna, its distance, the bound and
    ``per_antenna``.
    An antenna on or above the shell of ``jones.Z`` has no bound, so it is refused
    at any tolerance.
  - The bounds are closed forms, derived in :ref:`antenna-geometry`. For an
    antenna 1 km away (latitude -30.72 deg) they are 9.1e-4 rad in the ``az_za``
    angle at 80 deg of elevation, and at 10 deg 12 mm of delay for a 2.3 m zenith
    delay and 5.2e-3 TECU for a 10 TECU column under a 350 km shell; at 300 km and
    10 deg the last two are 4.9 m and 1.7 TECU. Against the error evaluated with
    Earth-fixed vectors, over 45 cases from 14 m to 300 km, they were never
    exceeded and were reached to the four digits compared. ``per_antenna`` agrees
    with Astropy at antennas up to 316 km away to the two sites' difference in
    diurnal aberration (7.7e-8 rad there).
  - A ``constant`` ionospheric column or an explicit zenith delay, the same for
    every antenna, no longer cancels on every baseline under ``per_antenna``: two
    antennas see one source at two elevations.
  - IONEX pierce points of separated antennas now belong to parallel rays, under
    both choices. The reference position's elevation at each antenna's own
    latitude and longitude put two antennas 3 km apart 3212 m apart on a 450 km
    shell at every elevation; it is 3000 m at 90 deg and 2142 m at 20 deg, so the
    differential column was 7 to 50 % too large.
  - The North of the sky's ``(North, East)`` pair points to the Celestial
    Intermediate Pole instead of geodetic latitude, in the Q/U transport, in ``P``
    and in the sky rotation of full-efield beams. ``DirectionBatch`` declinations
    and right ascensions agree with Astropy's ``TETE`` to 1e-14 rad; they were off by polar motion, 1.6e-6 to 2.2e-6 rad at the epochs checked.
    On the polarized characterization workloads under ``celestial`` the cubes
    moved by 2.2e-7 to 2.5e-7 of their peak. The full-efield workload, where the
    pole cancels, moved by 3.2e-16, and the unpolarized HEALPix workload not at
    all.
  - The horizon mask and the primary beam ``E`` are still evaluated at the array
    reference position under both choices.

- **The beam ceiling of the m-mode frame certificate is an upper bound.**
  ``BeamSystem.voltage_operator_ceiling`` could return less than the largest
  response. It now bounds the response, up to floating-point rounding of the
  evaluated matrix, for every beam the runtime loads. Sampled maximum, old value
  and new value in the cases the tests build:

  - a scalar BeamFITS file between two channels, where cubic frequency
    interpolation exceeds the stored unit peak: 1.25, 1.0, 1.25;
  - a BeamFITS grid with the horizon halfway between two rows, where bilinear
    interpolation takes a share of the row below: 3.0, 1.0, 3.0 for a scalar file
    and 1.273, 1.131, 1.273 for a full-efield one;
  - ``beams.squint`` on a general feed pair 20 degrees apart, where
    ``C^-1 D_b C`` is not a unitary change of basis: 3.05, 1.0, 5.67;
  - a ``numerical_illumination`` whose ``te10_ground_plane_bor1_v1`` waveguide
    is wide enough for the dish field to change sign, so that it radiates more
    off axis than on axis (walls of 4 and 2 wavelengths, effective ``f/D`` 0.5):
    5.34, 1.0, 9.70.

  Visibilities do not change. ``mmode`` refuses squint, so the first, second and
  fourth cases are the ones its frame certificate could meet. Its error bound for
  a source that crosses the horizon scales with the square of the ceiling, so
  such a run gets a wider bound and a new certificate digest. In eight m-mode runs
  compared with the previous code, the digest moved in two: scalar files read
  with ``bilinear`` between channels, with a horizon-crossing source. The
  certificate refused both before and after, and no run changed its outcome.

- **BeamFITS responses between the stored samples.**

  - Full-efield files (``normalization: uvbeam_peak_common_v1``) are interpolated
    in a basis that does not turn with azimuth (``J R(az)^T``) instead of in the
    stored azimuth and zenith-angle components. Within 5 degrees of the zenith,
    crossed dipoles on a 2 by 1 degree grid are now off by 3.8e-5 of the peak
    response instead of 1.9e-4. Near the horizon the same bare dipoles are off by
    3.0e-4 instead of 1.5e-4: the bilinear gain is at the zenith. Results and
    ``scientific_sha256`` change for every run with such a file; the fingerprint
    names the basis (``angular_interpolation_basis``). Scalar files are unchanged.
  - ``angular_interpolation: bicubic`` is accepted beside ``bilinear``, which stays
    the default, for scalar and full-efield files. On a 1 degree grid the largest
    error over 60 000 directions falls from 7.6e-5 to 2.6e-9 for crossed dipoles
    and from 3.5e-3 to 6.2e-5 for a 10 degree beam. A file with fewer than four
    zenith-angle rows is refused under it. One smooth scalar file that
    ``mmode`` refused under ``bilinear`` (frame certificate) runs under it. Because a cubic spline can exceed its
    samples, ``BeamSystem.voltage_operator_ceiling`` bounds it by its spline
    coefficients.
  - The beam guide states that the illumination sizes ``b_over_lambda``,
    ``narrow_wall_over_lambda`` and ``height_wavelengths`` are fixed in
    wavelengths, so those illuminations do not change with frequency.

- **Beam phase sign and the visibility formula of exported files, corrected in
  the documentation and in the ``HISTORY`` of exported files.** No result and no
  stored visibility changes.

  - The beam guide says which ``time_convention`` reading reproduces which
    simulator: ``exp_plus_i_omega_t`` has matvis's beam phase and
    ``exp_minus_i_omega_t`` pyuvsim's. It also says which convention pyuvdata's
    MWA beams, FEKO exports and ``HERA_NicCST.beamfits`` hold, as far as that is
    known.
  - The migration guide and the docstring of
    ``to_pyuvdata_unprojected_convention`` gave the convention of pyuvdata, matvis
    and pyuvsim as ``V_12 = sum J_1 B J_2^H exp(+2 pi i b.s / lambda)``. In
    RadioSim's ``J`` and ``B`` pyuvdata's is
    ``sum conj(J_1 B J_2^H) exp(+2 pi i b.s / lambda)``, which is what the writers
    store and matvis computes; pyuvsim conjugates the other antenna's beam.
  - The ``visibility_convention=`` ``HISTORY`` line of UVFITS and Measurement Set
    files now has that conjugate, for zenith and tracked runs. The bytes of every
    exported UVFITS and Measurement Set file therefore change, in that line alone;
    HDF5 and summary JSON never held it, and ``scientific_sha256`` and
    ``provenance_sha256`` do not change. RadioSim's readers do not interpret the
    line, so files with the old one still load.
  - The optional pyuvsim comparison has its first case with complex beam files:
    two different displaced dipoles. Under ``exp_minus_i_omega_t`` the plainly
    conjugated cube agrees with pyuvsim 1.4.0 to 7e-10 of the largest visibility
    in all four correlations (one-degree grid, cubic interpolation in both codes);
    under ``exp_plus_i_omega_t`` it differs by 1.7 times that visibility.

- **Exports of a smeared run state the correlator delay behind the smearing.**
  ``jones.Q`` smears about the delay of the run's phase centre (the local zenith
  at every sample, or the tracked centre), while a UVFITS or Measurement Set file
  is phased to one sidereal centre and said nothing about it. Both formats now
  carry one ``smearing=...`` HISTORY line and a ``smearing`` field in the
  projection record, and the JSON summary has ``jones.smearing``: the averages
  taken, the direction the correlator compensated and the residual delay, with
  ``bandwidth_delay_terms`` when ``Q`` records that list. No visibility changes,
  and a run without ``Q`` writes neither the line nor the field.

- **UVFITS and Measurement Set tables state what CASA reads from them.**
  Checked with CASA 6.7.6 on three-antenna linear and circular runs.

  - UVFITS: the antenna table has ``TIMSYS = 'UTC'`` beside pyuvdata's
    ``TIMESYS``. ``importuvfits`` reads only the first and labelled the times
    TAI, 37 s off; it now labels them UTC.
  - UVFITS: a dish diameter that single precision does not hold exactly is
    rounded (14.6 m becomes 14.600000381469727 m) instead of refusing the
    format. Only a diameter outside the single-precision range is refused.
  - Measurement Set: the ``ANTENNA`` and ``FEED`` tables have one row per
    antenna. A layout numbered from 1 used to gain a nameless antenna 0, so CASA
    counted 4 antennas for 3; one numbered 5, 9, 30 gave 31 rows. ``ANTENNA1``
    and ``ANTENNA2`` are now row numbers, the instrument's numbers are in the
    ``ANTENNA`` keyword ``radiosim_antenna_numbers``, and
    ``read_measurement_set`` returns them.
  - Measurement Set: ``OBSERVATION.TIME_RANGE`` spans the first exposure's start
    to the last one's end (it was ``[0, 0]``), and ``FEED.POL_RESPONSE`` is the
    identity (it was zero).

- **UVFITS and Measurement Set geometry and times are exact to the format.**
  Measured on 3 antennas (longest baseline 1.75 km), 7 samples of 613.4375 s
  from ``2025-03-04T05:06:07.123456``, with the phase centre at seven positions
  (three drift sites, four tracked centres), against Astropy directions at the
  exact sample times.

  - ``u`` and ``v`` point along the exact image of the phase frame's north.
    pyuvdata's frame position angle, taken along a 1 degree chord, turned them
    about ``w``: the error was 1.2e-5 of the longest baseline for a zenith at
    declination -31 degrees, 8.4e-5 for a tracked centre at 69 degrees and 4e-2
    for a zenith at 89 degrees. It is now at most 6.4e-13. The turn changes no
    visibility, but it rotates an image made from the file.
  - ``uvw``, sidereal time and phasing use each sample's two-part UTC instant.
    They used pyuvdata's one-part Julian date, up to 2.0e-5 s off, which moved
    ``w`` by up to 2.3e-6 m and the stored visibilities by up to 3.5e-6 of the
    largest one. A tracked ``float64`` UVFITS file now holds exactly the
    conjugated solver cube; a zenith-drift one agrees with it to 1.2e-14.
  - The files store those instants: UVFITS ``DATE`` was up to 1.9e-5 s off and
    is now within 1.5e-11 s, Measurement Set ``TIME``, ``TIME_CENTROID`` and the
    ``POINTING`` times are the nearest float64 second count, within 4.8e-7 s.
    ``read_uvfits`` and ``read_measurement_set`` return them as two-part Julian
    dates instead of rebuilding one from pyuvdata's array.
  - Antenna offsets are rotated from ENU to ITRS directly. Through absolute
    geocentric coordinates they were up to 1.2e-9 m off; they are now within
    2e-13 m in UVFITS. A Measurement Set stores absolute positions, so there
    the limit stays about 5e-10 m. The ``uvw`` no longer depend on either.
  - ``PROJECTION_TRANSFORMATION`` and ``TRACKED_PROJECTION_TRANSFORMATION`` have
    new identities, and RadioSim's readers refuse files written under the old
    ones; see the migration guide.

- **Breaking: a HEALPix run states its pixel-sum accuracy.**
  ``visibility.pixel_sum_accuracy`` is required with ``sky_representation:
  healpix_map`` and ``hybrid``, between 0.001 and 0.1, with no default. It is the
  target of the HEALPix sampling advice, a fixed 1e-2 until now. A document that
  omits it is refused, and one that sets it under ``point_sources`` is refused
  too. ``radiosim simulate --sky-model gsm`` takes it as ``--pixel-sum-accuracy``.

  - The value changes the advice and its warning only. For
    ``configs/hybrid_sky_example.yaml`` run at 0.01 on this and the previous
    commit, the visibilities and ``scientific_sha256`` are identical and
    ``provenance_sha256`` differs, because the resolved configuration now holds
    the field. Both hashes of the two shipped point-source examples are unchanged.
  - The warning names the field and its value, and says that the limit does not
    cover independent values in the pixels. For a BeamFITS beam it now says that
    the limit is an estimate from the file's grid step; it claimed the accuracy
    there, where none was measured.
  - Point-source runs no longer compute the advice, which they never logged.

- **HEALPix sampling advice at a stated accuracy.** The fixed factor of five pixels
  per feature is gone. The error of the pixel sum of beam, fringe and sky was measured
  for the analytic beams against a converged integral, and the advice now follows it
  (``docs/user_guide/beam_models.rst``, "HEALPix sampling advice").

  - **Breaking:** ``derive_beam_sampling_requirement`` needs ``accuracy``, the
    acceptable error as a fraction of the autocorrelation, from 1e-3 to 1e-1.
    ``BeamSamplingRequirement`` loses
    ``safety_factor`` and gains ``accuracy`` and ``limiting_condition``.
  - The beam and the fringe were added in different units. An analytic beam
    product now counts as wavelength over diameter for two equal dishes, half of
    the angular frequency used before; ``product_feature_scale_rad`` doubles for
    analytic beams. In these units beam and fringe do add: the sum starts to alias
    at 1.1 to 1.3 pixels per combined scale in 36 beam and NSIDE cases, against 0.7
    to 1.3 in the old units. The advice asks for two.
  - Two errors that the old rule did not name have their own limits: a pole of
    the map grid inside the beam, and the horizon cut.
  - At 1e-2, two equal 14 wavelength dishes on an 80 wavelength baseline get
    NSIDE 256 (1024 before) and their autocorrelations 128 (256 before). Beams
    below about 3 wavelengths with short baselines get NSIDE 64, more than
    before, because of the horizon.
  - Not covered: sky structure finer than the pixels, and BeamFITS beams, whose
    scale describes the file's grid. No NSIDE is changed by the advice.

- **Sky support code: clustering, memmap files, union deduplication, linear
  polarization and the HEALPix sampling advice.**

  - The angular power spectrum of clustered extragalactic sources is no longer
    short at high multipoles. The quadrature missed the singular end of the
    ``chi**-gamma`` correlation. With ``gamma = 0.8`` it was 0.97 % low at
    multipole 100, 4.8 % at 383 and 26 % at 1535; against a 40-digit closed form
    (``gamma`` 0.05, 0.821, 1.5 and 1.95, multipoles 0 to 383) the new one is
    within 1e-10. Every clustered draw of ``extragalactic_point_sources``
    changes; isotropic draws do not. ``power_law_acf_to_cl`` loses its
    ``n_quad`` argument.
  - Clustered source rates that fall below zero are still clipped, and the
    others are now scaled so that the expected number of sources stays that of
    the source counts. Clipping raised it: by 8.3 % for a Gaussian overdensity
    of standard deviation 1 and by 19 % at 1.4. A draw with nothing clipped is
    not touched by this.
  - Sky maps written under a ``memmap_path`` that already holds maps go to new
    files (``i_maps-2.dat`` and so on). They overwrote the files earlier models
    still read: a 1 Jy map became a 50 Jy one, ``with_memmap_backing`` into a
    model's own directory zeroed it, and combining in an input's directory lost
    that input. ``finalize_cube`` takes the array alone.
  - A catalogue query over a union of regions drops a row only when its
    position agrees too, not on the name or identifier alone, which dropped
    distinct components listed under one name.
  - **Breaking:** ``compute_linear_polarization`` evaluates point sources at
    ``frequency`` with their spectrum and rotation measure; it returned the
    reference values whatever the frequency. A model holding both points and a
    map needs the new ``payload`` argument; its points were ignored.
  - The HEALPix sampling advice counts the fringe of each selected baseline. It
    looked at the beams alone and called a grid fine that aliases long
    baselines. ``BeamSamplingRequirement`` gains ``fringe_scale_rad`` and
    ``integrand_feature_scale_rad``, and the warning names both scales. It is
    still a log message: no NSIDE changes. Runs with long baselines get larger
    recommendations than before.

- **Sky containers: units, checks, dense copies and float64 columns.** Old
  values were measured on ``af63110``.

  - A HEALPix map given in ``Jy/sr`` is held in the kelvin of the law the model
    declares. It was always converted with Rayleigh-Jeans, and a
    ``brightness_conversion="planck"`` model then read that kelvin with the
    Planck law. Uniform NSIDE 4 maps at 120 and 150 MHz: a 1000 Jy/sr map came
    back 1.3e-3 and 2.5e-3 low and a 1 Jy/sr map 0.78 and 0.97 low; both now
    return the given intensity within 4e-16. The same holds for Q, U and V
    under ``polarization_brightness_conversion``, and for
    ``coherent_brightness_conversion``. ``HealpixData.intensity_maps`` is new
    and names the maps given in ``Jy/sr``. Maps given in kelvin are unchanged.
  - A ``Jy/sr`` map passed to ``HealpixData`` with positional arguments is
    converted. It was stored unconverted, so a 1000 Jy/sr map at 150 MHz became
    1000 K instead of 1.4466 K. ``SkyModel`` likewise applies its precision to a
    positional payload, and ``SkyProvenance`` derives its coverage fields from
    positional arguments; both read keyword arguments alone.
  - ``SkyModel.check()`` reports positions that are not directions in radians,
    non-finite Stokes Q/U/V, rotation measures, spectral coefficients and
    sampled spectra, and map pixels that are not finite or are
    ``healpy.UNSEEN``; it passed all of them. It warns about a source whose
    polarized flux exceeds ``|I|``.
  - ``HealpixData.to_dense()`` works on a sparse map with attached native
    polarization evidence, such as one reloaded with ``load_skyh5``; it raised
    ``native identity materialization mismatch``. The new
    ``SkyModel.to_dense()`` densifies a model and issues the evidence again for
    the dense map.
  - ``ref_freq`` and the rotation measure are float64 in every container, under
    every precision preset. ``single`` and ``mixed`` rounded them to float32:
    151234567 Hz was stored 7 Hz low. ``with_reference_frequency`` re-anchors at
    the requested frequency, not at its float32 neighbour. Results under those
    two presets change where the package evaluates the catalogue on the host.
    Sample: 200 polarized power-law sources with rotation measures within 100
    rad/m^2, two antennas, two time samples. Metric: largest difference from the
    ``double`` cube over its largest visibility. A catalogue tabulated at the
    run's channels went from 1.1e-5 to 6e-7, a re-anchored one from 8.8e-6 to
    4.8e-6, a rasterized one from 4.2e-6 to 3.6e-6. A plain catalogue keeps its
    bits (8.8e-6), because the direct-sum solver itself evaluates a closed-form
    spectrum in float32 there. ``double`` cubes are bit-identical in all four.
  - **Breaking:** ``materialize_healpix_model`` refuses a model that also holds
    a HEALPix map; it returned the rasterized sources and discarded that map.
    ``prepare_sky_model`` adds the sources to the map.
  - **Breaking:** ``healpix_map_to_point_arrays`` refuses Q/U/V maps when
    neither ``freq_index`` nor ``observation_frequencies`` says which channel
    the plane is; it returned unpolarized sources.

- **The sum over sources is pairwise, JAX starts from NumPy's bits, and the
  compiled kernel is reused.** Results of the ``rime`` solver move at rounding
  level, and so does ``scientific_sha256`` of every run whose cube moves.

  - NumPy and Dask add the sources in a fixed pairwise order
    (``radiosim.backends.numpy_backend.folded_sum``, reached through the new
    ``ArrayBackend.stable_sum``) instead of one after another. With 1048576
    random-phase sources the error against an exactly rounded sum falls from
    9.8e-14 to 5.4e-16 of the visibility. Over 41 documents (Apple M1 Max) the
    cubes moved by at most 5.1e-15 of the largest visibility at ``double`` and
    4.4e-7 at ``single``. Dask ``whole_array`` stays bit-identical to NumPy.
  - A ``jones.Q`` that smears the products of two feeds differently gave last
    bits that depended on how many baselines and time steps shared one kernel
    call. It no longer does.
  - The baselines are divided by the wavelength on the host for every backend.
    ``uvw_in_wavelengths`` takes the ``backend`` that receives the result. The
    largest difference between JAX-CPU and NumPy over 37 ``double`` documents
    falls from 9.1e-13 to 7.1e-16 of the largest visibility.
  - JAX compiled the kernel again on every solve; it now compiles each operand
    shape once per process. Repeated solves of four small problems take 0.38 to
    0.88 of the time (M1 Max).
  - Benchmark records are schema ``radiosim.benchmark.v2``: the new
    ``first_call_kernel_traces`` and ``steady_state_kernel_traces`` say which
    timed calls contain a compilation.

- **Q can smear the products of two feeds differently.**
  ``jones.Q.bandwidth_delay_terms`` now accepts ``X``, ``Rc`` and a ``Kd`` whose
  two feeds differ, which were refused because ``Q`` was one real factor shared by
  the four correlations. With one of them listed, the channel average is one
  complex factor per product of two native feeds: a finite sum of sincs over the
  signal paths, exact for delays that do not depend on frequency, the cable
  reflection included. It is applied to each source inside the compiled kernel,
  and the reporting-basis transform ``H`` is applied after the sum.

  - Against the same run averaged over 64 frequencies of the channel (one
    polarized source, three antennas, 1 and 4 MHz channels at 150 MHz), the
    largest error is 1.3e-14 of the largest averaged visibility for each term
    alone and for all three with ``T``, ``G``, ``D`` and linear receptors reported
    as circular. Leaving them out misses by 0.07 to 1.23.
  - Autocorrelations change when one of them is listed, and with ``Rc`` the factor
    can exceed 1, because it is relative to the ripple at the channel centre.
  - Runs that list none of them do not move: 41 documents are byte-identical
    before and after on NumPy, JAX-CPU and Dask ``whole_array`` (Apple M1 Max), and
    keep their fingerprints. With them, seven documents are bit-identical between
    NumPy and Dask ``whole_array``, and JAX-CPU is within 5.7e-14 of the largest
    visibility.
  - ``baseline_contraction`` takes an optional ``feed_smearing``;
    ``CrosshandJones`` has ``delays_s``, ``CableReflectionJones`` has
    ``cable_delays_s``, and ``C`` and ``H`` have ``matrices``.

- **First measured GPU run, and** ``RIMESimulator.supports_gpu`` **is** ``True``.
  The ``rime`` solver was run end to end through JAX on one NVIDIA RTX 3090 and
  compared with NumPy and JAX-CPU on the same Ryzen 9 5900X machine.

  - The GPU is slower on small problems: 1.49 against 0.14 s for 7 antennas and
    100 sources, 6.8 against 1.7 s for 37 antennas and 100 sources. It is faster
    on larger ones: 8.0 against 15.1 s for 37 antennas and 1000 sources, 39
    against 163 s for 127 antennas, 210 against 1462 s for 37 antennas and
    100 000 sources, and 17 against 140 s for a HEALPix map of
    ``nside: 64`` with 19 antennas (16 channels and 10 times each). Every number
    is in ``docs/user_guide/backends.rst``, "First GPU run".
  - At ``double`` the GPU results are within the tolerance JAX-CPU is held to,
    ``rtol = 1e-12``.
  - ``supports_gpu`` covers that one GPU and analytic beams. ``MModeSimulator``
    stays ``False``; no other GPU and no TPU was measured.
  - New tests marked ``gpu`` run the parity workloads on a GPU and skip where JAX
    has none.

- **A JAX backend computes on the device it was asked for.** In a CUDA build,
  ``get_backend("jax", device="cpu")`` stored its inputs on the CPU, computed on
  the GPU and reported ``device_kind: cpu``. New arrays are now committed to the
  backend's device. With one kind of device, as in every standard environment,
  nothing changes.

- **Single precision on a GPU keeps float32 precision.** XLA computed some
  ``complex64`` matrix products in TF32, whose mantissa has 10 bits, so a
  ``single`` run on the RTX 3090 was off by up to 1.7e-3 of the largest
  visibility. Full precision is now asked for, and the same run is off by 5.1e-7.
  41 documents are byte-identical before and after these two fixes on NumPy, Dask
  ``whole_array`` and JAX-CPU on an Apple M1 Max.

- ``JAXBackend.memory_info()`` reports the allocator's counters of a GPU:
  ``device_bytes_in_use``, ``device_peak_bytes_in_use``, ``device_bytes_limit``.

- **Several time steps share one call of the compiled contraction kernel.** Both
  direct-sum solvers prepare each time step on the host as before, then contract
  consecutive steps with the same number of visible sources in one call when all
  their baselines and channels fit in it. Runs whose single step already fills a
  call are scheduled as before. JAX takes at most four steps, and a number that
  divides the run; Dask takes one.

  - No result moves: 41 documents (sky types, every optional Jones term,
    receptors, Gaussian sources, a tracked phase centre, three workers, three
    precisions) are byte-identical on NumPy and on Dask ``whole_array`` before
    and after, also with five steps forced into every block, and on Dask with
    4096-byte chunks; JAX-CPU stays within 1e-12 of the largest visibility at
    ``double``. Both fingerprints are kept.
  - **Batching the time axis gains little.** On the runs it affects, a repeated
    JAX-CPU solve on one core of a Ryzen 9 5900X took 0.91 to 1.01 of the time;
    with all cores a two-step run is slower (1.19 in one measurement, 1.00 to
    1.06 in a second on the same node), and the first call is 8 to
    15 % slower. On an Apple M1 Max a four-step run with 4096 sources is about
    11 % slower. NumPy gains 6 % on a two-antenna run and is unchanged on the
    other ten problems.
  - JAX now joins its input arrays sixteen at a time, because XLA compiles one
    program per argument count. That helps larger JAX-CPU runs on the Ryzen:
    0.73 to 0.92 of the time on one core for five of the six problems with 14 or
    more antennas or 1000 sources, and 1.00 for 91 antennas, whose first call
    takes 7.3 instead of 10.4 s. On the M1 Max those problems did not change. A
    repeated JAX-CPU solve is still slower than a NumPy one on every problem
    timed. Every number is in ``docs/user_guide/backends.rst``.
  - ``RIMESimulator.get_memory_estimate`` counts every step of a block, and its
    ``details`` gain ``time_block``.

- **The frequency axis is inside the compiled contraction kernel.** Both
  direct-sum solvers used to call the kernel once per time and channel. They now
  hand it a block of channels at once, ``(B, F, S, 2, 2)``, and the antenna Jones
  matrices and the geometric phase of a call are formed for its own baseline
  chunk instead of for every baseline first. The host-side stages (Astropy
  transforms, horizon mask, Planck conversion, beam evaluation) and the one
  compilation boundary are unchanged.

  - No result moves: 41 documents (point, HEALPix and hybrid skies, every
    optional Jones term, ``M`` and ``Q``, general and single feeds, Gaussian
    sources, a tracked phase centre, three workers, three precisions, 1 to 33
    channels) are byte-identical on NumPy and on Dask ``whole_array`` before and
    after (arm64 and x86-64), and JAX-CPU stays within 1e-12 of the largest
    visibility at ``double``. Both fingerprints are kept.
  - The batch is sized for the backend. JAX takes up to 131072
    baseline-channel-source triples per call, NumPy up to 4096 (larger
    temporaries cost more time to allocate than the batching saves), and Dask one
    channel at a time, since a larger batch only adds tasks to its graph.
  - Speed depends on the backend, the machine and the number of cores, and
    **JAX-CPU and Dask are slower on some x86-64 problems**. Ryzen 9 5900X on a
    reserved node, time after over time before, three alternating pairs of runs;
    the table of every problem is in ``docs/user_guide/backends.rst``:

    - JAX-CPU held to one core, a repeated solve: slower on seven of fourteen
      problems, 1.04 to 1.26, worst for 7 antennas with 1000 sources and 17 %
      to 19 % for 37 antennas with 100 or 200 sources and few channels. Within
      2 % on three, and 0.74 to 0.94 on four, the most for 19 antennas and 1000
      sources.
      Two of the seven, 37 antennas with 200 sources, depend on what the process
      ran before: 1.17 and 1.08 there, 0.83 and 0.72 in a second job.
    - JAX-CPU with XLA's own threads on 20 hardware threads, seven of those
      problems: 0.71 to 0.85 on four and 0.98 to 1.02 on three.
    - The first JAX-CPU call, which also compiles, is what a single run pays. On
      one core it takes 2.7 s instead of 11.1 s for 91 antennas, but 2.9 s
      instead of 1.6 s and 10.8 s instead of 6.9 s for the two 65-channel
      problems; the other four moved by -5 to +13 %.
    - Dask ``whole_array`` is slower on all three problems timed: 1.12, 1.18 and
      1.26.
    - NumPy on one core takes 0.85 to 0.99 on eleven of fifteen problems and
      1.02 to 1.06 on four.

  - Apple M1 Max, the 128-tile MWA workload of ``pixi run bench`` (8128
    baselines, 100 sources, 12 channels, 4 times), two runs of each commit: the
    first JAX-CPU call takes 13.7 s instead of 42.5 s and a later one 11.4 and
    11.7 s instead of 15.9 and 16.0 s; NumPy takes 4.7 s instead of 4.8 and 4.9 s
    with a quarter of the traced peak memory (51 against 197 MB). The two-antenna
    workloads gain nothing: the NumPy and JAX-CPU medians moved by -5 to +12 %
    (one NumPy median doubled in one run and rose 2 % in the other), and Dask is
    5 to 13 % slower on the polarized, HEALPix and hybrid ones.
  - A repeated JAX-CPU solve is still slower than a NumPy one on every problem
    timed on either machine.
  - ``RIMESimulator.get_memory_estimate`` counts the new working set, and its
    ``details`` gain ``channel_block``. The PERF-001 retracing records accept
    leaf shapes with a channel axis.

- **Q can include the non-geometric delays in its bandwidth factor.** It used the
  geometric residual delay alone and did not say so. On one source, baselines of
  104 m, 1.04 km and 1.08 km, a 1 MHz channel at 150 MHz and ``Kd`` delays of 0,
  300 and -200 ns, it returned more than 0.9997 on every baseline, where the same
  run averaged over the channel (48 Gauss-Legendre frequencies) keeps as little
  as 0.651 of the amplitude.

  - ``jones.Q.bandwidth_delay_terms`` lists which of ``Kd``, ``T`` and ``Z``
    delay the signal before it is channelized; ``[]`` keeps the geometric delay
    alone. It is **required** when ``bandwidth_smearing`` is on and ``Kd``,
    ``X``, ``Rc``, ``T`` or ``Z`` carries a delay, and refused when nothing reads
    it. With ``Kd`` listed, the case above agrees with the channel average to
    2.2e-14. ``Z`` enters by its group delay at the channel centre, which is
    first-order (largest error 1.5e-4 at 1 TECU/km, against 1.3e-3 without).
  - ``X``, ``Rc`` and a ``Kd`` whose two feeds differ can be listed too; see the
    entry above.
  - ``SmearingFactorJones`` takes a required ``non_geometric_delays``
    (``NonGeometricDelays`` or ``None``), and ``DelayJones`` has a ``delays_s``
    property.
  - A run without a delay term keeps its visibilities and its Jones fingerprint:
    the absent field is left out of the record.
  - The documentation now says that the time factor is first-order (the fringe
    rate is held at its value at the sample centre), that the factor can be
    negative, and that the latitude in the fringe rate is geodetic.

- **m-mode: the troposphere on a lower sky (every m-mode** ``scientific_sha256``
  **moves; cubes of runs with** ``T`` **change within their recorded deficit).**
  ``jones.T`` passed the truncation gate with the lowest source at 35 deg and failed
  at 20. The slow factor was the opacity, not the delay or the horizon: the delay
  common to two antennas cancels (a 20 deg sky passed with the delay alone and the
  ``simple`` mapping), and no source of such a sky meets the horizon. Below the
  lowest source the kernel is free, and the solver folded the direction there down
  to 0.27 of the lowest ``sin(el)``, where ``1 / sin(el)`` is 3.7 times its value at
  that source. It now continues ``1 / sin(el)`` itself, as a Taylor polynomial about a
  mirror plane just below the horizon, with an order that grows with ``lmax``; at
  and above the lowest source nothing changes, bit for bit. No gate limit changed.
  Two polarized sources at latitude -50, 3.4 to 4 m baselines, 50 MHz, 0.05 neper of
  zenith opacity, ``quadrature_nside`` 32: the gate passes at 22.5 deg from ``lmax``
  16 and at 20 deg from 24, with ``simple`` and ``niell``, and at 17.5 deg (``lmax`` 24)
  and 15 deg (40) with ``simple``. At 20 deg and ``lmax`` 24 tier 1c's residual fell
  from 1.2e-3 to 1.1e-4 of the largest visibility. Each of these runs differs from
  ``rime`` by its recorded deficit to 3e-6. 12.5 deg is still refused at ``lmax`` 32
  and 48. At 35 deg the converged cube is within 2.4e-6 of ``rime`` (7.7e-6 before, 50
  and 60 MHz), and the ``simple`` mapping now passes at 60 MHz too. The refusal of a
  run with ``T`` names its lowest elevation and
  these limits.

- **m-mode: a static turbulent ionosphere (every m-mode** ``scientific_sha256``
  **moves).** ``jones.Z.tec.kind: turbulent`` without a ``drift`` runs under
  ``execution.simulator: mmode``; the refusal ``mmode_ionosphere_turbulent`` is gone.
  The screen's uniform background takes the harmonic path. What its fluctuation
  adds is integrated exactly along each source's own track, over every exposure,
  with panels that follow the screen's 1 m wavelength, so the screen is nowhere
  band-limited. The certificate integrates the same tracks with a 64- and a
  128-node rule on different panels and in both frames. No gate or certificate
  limit changed, and a screen too strong for the frozen frame is refused by the
  certificate. Fixture: three antennas with 3.4 to 4 m baselines, 50 MHz, 0.1 TECU
  rms at 10 km, two polarized sources 8 and 15 deg from the pole, ``lmax`` 16, 49
  samples. The fluctuation moves the cube by 7.7e-3 of the largest visibility, the
  run passes with a deficit of 3.257e-4 (3.255e-4 with the uniform column alone),
  and the certificate's frame error is 7.8e-5 Jy of its 7.9e-5 limit. For one
  exposure of a source 1.5 deg from the pole, the fluctuation agrees with ``rime``
  to 6e-6 of itself on ``rime``'s own directions. Each rule takes 7.6e4 nodes
  per source and exposure there, and the integral 10 minutes with 6 workers on an
  M1 Max;
  ``execution.solver.workers`` now sets the threads of this integral.
  The refusal's stated evidence was itself wrong: it compared the harmonic sum
  with a ``rime`` average of eight samples per exposure, which does not resolve the
  screen. On the first exposure of the 15 deg source the resolved fluctuation is
  3.9e-3 Jy, and the eight-sample average misses it by 8.4e-3 Jy.

- **m-mode: sources near and across the horizon, polarized** ``celestial`` **and**
  ``az_za`` **frames, a better frozen frame and a stated accuracy (breaking; every
  m-mode** ``scientific_sha256`` **moves).** Fractions below are of the run's
  largest visibility; the fixture has three antennas with 3.4 to 4 m baselines and
  2.5 m dishes at 50 MHz, ``lmax`` 16 unless stated, and ``rime`` is averaged over
  each exposure.

  - **The frame certificate no longer refuses a source that rises or sets.** It
    took the sign of the elevation over an exposure piece beside a horizon root
    from an interval bound that treats the three terms of ``A cos + B sin + C`` as
    independent, so the bound straddled zero and the whole exposure went under the
    error disk: 0.63 and 0.70 Jy against a 5e-5 Jy limit for a 1.1 Jy source at
    Dec -30 and +20 deg under the short dipole. A piece outside every root
    enclosure has one sign, and its midpoint gives it. The same two runs now have
    1.4e-6 and 8.7e-7 Jy. No limit of the certificate changed.
  - **Each source takes the transfer its horizon behaviour needs.** One that stays
    up all day takes the transfer without the horizon's step, which is smooth and
    equals the kernel wherever the source goes; one that rises or sets takes the
    transfer with the step; one that never rises is left out. Circumpolar skies
    used to carry the unresolved step of a horizon they never meet: a source at
    Dec -60 deg, 0.7 deg above the horizon at its lowest, missed ``rime`` by 0.44
    and now by 2.7e-6; two polarized sources under ``ludwig3`` by 8.65e-2 and now
    by 2.9e-4; a map zero north of Dec -62 deg (``nside`` 4) by 1.5e-2 and now by
    1.8e-4; the runs with ``T``, ``Z``, squint, tilts or all ten Jones terms by
    2.2e-2 to 2.7e-2 and now by 6e-4 to 9e-4.
  - **The horizon's step is integrated on the half sphere above it.** On the
    iso-Gauss grid the horizon crosses the rings, and ``quadrature_nside`` 8 and 16
    gave cubes 0.05 to 0.08 Jy apart for those two crossing sources; the new grid
    gives 3.6e-8 Jy.
  - **What crossing sources cost.** Their harmonic sum still converges slowly: at
    Dec -40 to 40 deg the difference from the direct sum is 0.13 to 0.23 at
    ``lmax`` 16 and 0.05 to 0.11 at 32. The gate refuses a source whose track runs
    beside the horizon (within about 10 deg of the circumpolar limits here). A
    full-sky ``nside`` 4 map passes the certificate; the gate refused it at ``lmax``
    16 (0.114) and passed it at 32 (0.068). The table is in :doc:`user_guide/configuration`.
  - **Polarized** ``celestial`` **and** ``az_za`` **runs converge where no source is
    near the singular point.** The receptor basis winds about the celestial poles
    or the zenith, and the kernel's jump there made every source converge as
    ``l**-2``. The response is now multiplied by a window that is 1 wherever a
    visible source goes and 0 at that point. ``az_za`` passes the gate with the
    closest source 31 deg from the zenith at ``lmax`` 24 (residual 3.7e-4), and
    ``celestial`` with one 22 deg from the pole at 32 (3.7e-4); 15 deg from the pole
    needed 48. Closer sources are still refused, as are all three at ``lmax`` 16.
  - **Frame model** ``radiosim.frozen-cirs-rigid-era.v2``. The celestial frame is
    frozen at the middle of the cycle instead of its start, and the site's diurnal
    aberration is applied as a fixed map of ground directions. Over a day the
    largest direction error against Astropy fell from 3.0e-6 to 1.1e-6 rad (400
    directions, 9 times), and at the anchor it is 9e-11 rad. ``v1`` is refused with
    guidance.
  - **Gate** ``sci004_two_tier_direct.v5``. Tier 1b, which was recorded only, now
    holds the production cube's quadrature shell to tier 1a's ``1e-8`` limits. Tier
    2 also accepts a deficit within ``1e-8`` of the largest visibility, where two
    levels at rounding noise have no ratio. No other limit changed.
  - **New required field** ``execution.mmode.deficit_tolerance``: the largest
    tier-2 deficit accepted, as a fraction of the largest direct visibility, or
    ``recorded_only``. The gate used to pass deficits of several per cent without
    being asked.
  - **The gate record is stored.** ``result.solver.direct_gate`` is part of the
    solver snapshot, so it enters ``scientific_sha256`` and every result file, and a
    loaded HDF5 result returns it instead of refusing. HDF5 files of m-mode results
    written before this are refused for the missing key.
  - **The dense stages run on the selected backend.** The per-``m`` products and the
    time synthesis of every cube go through ``contract_per_m_block`` and
    ``synthesize_time_series`` on ``execution.backend``, in blocks from
    ``schedule_mmode_blocks``; they used to run in NumPy whatever was selected, and
    ``actual_backend`` now names the selected backend. A ``working_memory_bytes``
    below one block is refused at ``run()``. JAX-CPU agrees with NumPy to 1.4e-15 and
    Dask with whole-array chunks bit for bit. NumPy stays the fastest: see :doc:`user_guide/backends`.
  - **The horizon scan is smaller and faster.** Each direction is cut at its own
    frozen roots instead of at every direction's, so its matrix no longer grows with
    the square of the direction count. A complete run at ``lmax`` 16 and
    ``quadrature_nside`` 8 took 98 s against 162 s on an M1 Max. The
    scan evaluates 4253 boundaries per direction at ``lmax`` 32 with 79 samples
    instead of 24821, and at ``lmax`` 64 with 143 samples its matrix is 2.0 GiB
    instead of 39.2 GiB. A complete unpolarized run at ``lmax`` 64 (two sources,
    145 samples, ``quadrature_nside`` 32) now finishes: 37 minutes on one core and
    17.8 GiB on an x86-64 machine with 92 GiB.

- **Dead code and stale text removed.**

  - ``radiosim.io.readers`` (an h5py helper that printed a file's contents)
    and ``radiosim.utils.validation`` (three array validators) are gone.
    Nothing in the package, tests or documentation imported either; the
    pre-flight check that collects every configuration error is
    ``collect_config_issues`` in ``radiosim.io.config``.
  - Members with no caller in the package are removed:
    ``VisibilitySimulator.validate_inputs``, ``JonesTerm.is_baseline_dependent``,
    ``JonesChain.remove_term``, ``JonesChain.has_term``,
    ``JonesChain.get_enabled_effects``, and ``JAXBackend.jit``, ``grad`` and
    ``vmap`` (compilation goes through ``ArrayBackend.compile``).
    ``JonesBaselineTerm.term_status`` is now abstract: no class inherited its
    ``"planned"`` default, so a new baseline term must declare its status.
    ``JonesTerm.term_status`` keeps its ``"planned"`` default, which test
    doubles in the suite inherit.
  - Docstrings in ``radiosim.simulator`` no longer describe an FFT simulator as
    a peer, name ``'fft'`` or ``'matvis'`` as simulator names, or call the
    direct-sum solver "the implementation from RadioSim v0.1.x"; an FFT/NUFFT
    or matrix-based solver is described as a candidate for a future
    registration. The memory-estimate warning no longer suggests an FFT-based
    simulator. The m-mode scope is stated as it stands: point and Gaussian
    skies with power-law or piecewise power-law spectra, scalar and full-efield
    beams, all three ``receptors.frame`` values, and no optional Jones terms.
  - The header comment of ``radiosim.cli.main`` that listed "future
    enhancements for v0.3.0+" and cited a ``LEGACY_CODE.md`` that does not exist
    is removed.

- **Backend provenance states what the run did.** These change
  ``provenance_sha256`` and never ``scientific_sha256``; measured on fixed-path
  runs of a three-source sky before and after, ``scientific_sha256`` was equal
  in all seven cases and ``provenance_sha256`` moved in exactly the two below.

  - ``compilation_used`` is ``True`` only when the compiled contraction kernel
    was called during the solve. It used to copy the backend's capability, so a
    JAX ``rime`` run whose sources never rose recorded ``True`` with no kernel
    call; it now records ``False``. ``JAXBackend.compile`` counts calls of the
    functions it returns (``JAXBackend.compiled_calls``), and the result
    compares the count before and after the solve.
  - ``actual_precision`` of an ``mmode`` run is the precision the m-mode
    pipeline computed at (``float64`` in every role), not the requested
    precision. A ``mixed`` m-mode run recorded ``float32`` for ``default`` and
    ``output``; only the output cube is cast to the requested dtype, which
    ``result_dtype`` already states.
  - ``RIMESimulator.get_memory_estimate`` and
    ``VisibilitySimulator.get_memory_estimate`` take a ``precision`` keyword and
    size each array at its role's dtype (the phase path stays ``complex128``);
    without it they size as ``double``, which is the old estimate byte for
    byte. ``Simulator.get_memory_estimate`` passes the run's precision and no
    longer scales the result by the weighted ``estimate_memory_factor``, so its
    ``precision_factor`` is always ``1.0``.
  - Not changed: ``execution_path`` still reads ``"polarized"`` when the point
    solver ran its Stokes-I specialization for an unpolarized sky. The field is
    part of ``scientific_sha256`` and the result model accepts only
    ``"scalar"`` and ``"polarized"``, so correcting it moves scientific pins and
    needs a result-model change; it is left for a separate decision.

Changed (realistic foreground)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- **The bright catalogue is cut at the diffuse map's threshold with each
  source's own spectrum (breaking).** ``realistic_foreground`` carried
  ``haslam``'s 2 Jy at 408 MHz to the catalogue's frequency with one index,
  -0.7, for every source. On the 13,283 GLEAM EGC rows at or above 1 Jy at
  200 MHz that put 225 sources in both layers (7.27 per cent of the catalogue
  layer's flux at 150 MHz) and 200 in neither (3.58 per cent). Each source is
  now evaluated at 408 MHz with its own spectrum and kept if it reaches 2 Jy;
  with a 1 Jy floor the same rows give 0 and 0. The catalogue layer declares its
  completeness from 2 Jy at 408 MHz, so the disjointness check passes without
  ``assume_disjoint``.
- **bright_catalog_spectral_index_range is required beside a thresholded
  template (breaking).** ``bright_catalog_flux_min_jy`` is now only how deep the
  catalogue is loaded, and it must reach every source the map lacks with an
  index in the range. A floor too high for it is refused with the highest one
  that works; a lower floor, refused before, is accepted. This replaces the rule
  further down that the floor must equal the scaled cut. Sources outside the
  range can still be in neither layer, and a ``UserWarning`` counts the loaded
  ones that show it.
- ``configs/realistic_foreground_example.yaml`` states a range of -2.5 to 2.1
  and a 0.44 Jy floor (it was 3.2943604304344283 Jy).

Changed (synthetic sources)
^^^^^^^^^^^^^^^^^^^^^^^^^^^

- **A given seed now draws a different sky (breaking).** This holds for every
  ``poisson_confusion`` and ``extragalactic_point_sources`` draw, and for a
  ``realistic_foreground`` with a confusion band. ``test_sources`` draws the
  same sky as before.
- **One independent stream per loader, count model and band.** All draws came
  from ``default_rng(seed)`` with the source count first, so two bands or two
  loaders under one seed got the same count deviation: over 60 seeds the counts
  of two ``poisson_confusion`` bands and an isotropic extragalactic draw had
  correlation 1.0000. Each population now has its own
  ``numpy.random.SeedSequence`` child stream. Over 40000 seeds the three
  correlations are -0.011, -0.001 and 0.004, with a standard error of 0.005.
  Adding a population does not change the draws of the others. The region is
  not part of the stream, so give one population in two regions two seeds.
- **Source counts are integrated to rounding.** The integral of ``dN/dS`` used
  a 4096-point trapezoid rule and was high by 1.2e-7 to 7.4e-6 (7 bands of the
  4 presets, against 30-digit mpmath integrals). It is now Gauss-Legendre in
  ``ln S`` and within 9e-16. The flux sampler had the same error in its law: for
  Gervasi et al. 2008 over 1 uJy to 100 Jy its mean flux was high by 6.1e-6 and
  is now within 1e-12.
- **poisson_confusion asks what an index outside [-2.5, 0.5] becomes.** Its
  documentation promised a truncated normal and the code clipped. When a drawn
  index falls outside, ``spectral_index_bounds`` is now required: ``clip`` (the
  old behaviour) or ``truncate``. In ``realistic_foreground`` it is
  ``confusion_spectral_index_bounds``. At the default (-0.8, 0.2) an index falls
  outside with probability 4e-11, so a default load is not asked.
- **test_sources polarization is physical and signed.** A source with
  ``polarization_fraction**2 + stokes_v_fraction**2`` above 1 is refused, in
  YAML and in ``create_test_sources``, and so is a negative
  ``polarization_fraction``. A negative ``stokes_v_fraction`` gives negative
  Stokes V; it was dropped in Python and refused in YAML.

Changed (point loaders)
^^^^^^^^^^^^^^^^^^^^^^^

- **pyradiosky_file cuts on flux only when asked.** Its ``flux_limit`` default
  of 0 removed every source with a negative Stokes I. Without ``flux_limit``
  every source with a finite Stokes I now loads; ``flux_limit: 0.0`` still
  removes the negative ones. A zero-mean model of 48 random fluxes reloaded 22
  sources after ``save_skyh5`` and now reloads 48, with the same fluxes bit for
  bit (power law, one channel and three channels). A source dropped because its
  Stokes I is not finite is counted in a warning.
- **A one-channel full skyh5 file keeps its sample.** It loaded as a flat
  spectrum with a ``LossyConversionWarning``, or was refused under
  ``spectral_loss_policy: error``. It now loads as a one-channel sampled
  spectrum under both policies, so like any ``full`` file it is refused at
  another frequency (``OffGridFrequencyError``). A one-channel ``subband`` file
  is a band average and still follows ``spectral_loss_policy``.
- **Both skyh5 loaders store one fallback index.** ``skyh5_multifile`` stored a
  ``spectral_index`` of 0 beside the sampled spectrum and ``pyradiosky_file`` a
  two-point slope. Both now store the slope between the lowest and the highest
  channel, or 0 where the two fluxes differ in sign or one is zero. Only code
  that drops the sampled spectrum reads it.
- **BBS Gaussian shapes need their frame (breaking).** ``OrientationIsAbsolute``
  was ignored and every shape read at the source. A Gaussian whose row does not
  state it true now needs ``gaussian_shape_frame``: ``source`` (the old
  reading, and OSKAR's) or ``phase_center`` with ``gaussian_phase_center_deg``
  (DP3's reading of a false or missing value). ``phase_center`` converts the
  ellipse to the source's own plane at load; the file's 100 x 40 arcsec shape
  at 30 deg becomes 102.3 x 41.6 arcsec at 45.5 deg for a source at (48.85, 33)
  deg and a phase centre at (25, 33) deg. It gives DP3's
  Gaussian factor to 1e-14 on baselines with w = 0 (DP3's formula evaluated in
  Python, 200 baselines for each of 4 shapes). DP3 leaves the w term out of
  that factor, so other baselines differ. ``write_bbs`` files state the column
  and load as before.
- **NVSS rows with two upper limits and a position angle need a choice
  (breaking).** Under ``size_upper_limits: half`` or ``limit``,
  ``limit_sizes_with_angle`` is required: ``ellipse`` (the old reading, the
  scaled limits at that angle) or ``point``. Rows without an angle keep their
  circle.
- **RACS says when max_rows cut the result.** A CASDA query that returns
  ``max_rows`` rows now warns, is noted in provenance and declares no
  flux-completeness band, as the VizieR loaders do.

Changed (FITS images)
^^^^^^^^^^^^^^^^^^^^^

- **Spectral axes are read through the WCS.** ``fits_image`` read ``CDELT3``
  alone and knew only ``FREQ``. A ``CD3_3`` header of 1 MHz channels loaded with
  1 Hz spacing, a ``PCi_j`` factor was ignored, and a velocity or wavelength
  cube became its first plane at every channel. Now ``CDELTi``, ``PCi_j`` and
  ``CDi_j`` agree, and ``VRAD``, ``VOPT``, ``ZOPT``, ``VELO``, ``BETA``,
  ``WAVE``, ``WAVN`` and ``AFRQ`` axes are converted to frequency and noted in
  provenance. Other spectral types, a velocity axis without a rest frequency,
  and an unnamed axis of several planes raise the new ``FitsSpectralAxisError``
  or ``FitsAxisError`` (both ``ValueError``). For random ``FREQ`` headers with
  ``CDELT3`` and 8 channels, the frequencies are unchanged bit for bit in Hz
  (8,000 headers) and differ by at most 7 ulp in kHz, MHz and GHz (12,000).
- **A single plane is the Stokes parameter its header names.** Any one-plane
  image loaded as Stokes I, whatever its ``STOKES`` code. A Q, U or V image now
  loads as that, with zero Stokes I, a warning and a note. An image with no
  Stokes plane (correlation products, code 0) raises ``FitsStokesAxisError``.
- **A patch image is partial sky.** The HEALPix route recorded every image as
  ``full_sky`` with coverage 1.0, and the point route gave no footprint. Both
  now record the image's footprint (ICRS, NSIDE 256, without blank pixels), cut
  to ``region``. All-sky CAR, MOL, AIT and CEA images stay ``full_sky``. Map
  and source values are unchanged bit for bit in 27 loads of IQUV ``FREQ`` cubes
  (SIN ICRS, TAN FK5 and CAR Galactic; K, Jy/pixel and Jy/beam; both HEALPix
  methods and the point route).

Changed (network)
^^^^^^^^^^^^^^^^^

- **Offline runs read cached pygdsm and PySM3 data.** Under
  ``execution.offline: true`` a ``diffuse_sky`` or ``pysm3`` load reads its
  data files from astropy's download cache (PySM3 also from its own data
  folders) and opens no connection; before, it was refused even with every
  file on disk. The provenance notes say so, and for pygdsm name the cached
  URL. A file that is not cached raises the new
  ``CachedDataUnavailableError`` (a ``ConnectionError``) naming it. Haslam and
  polarized PySM3 ``s1`` runs of the example recipe's instrument (ICRS,
  NSIDE 16) gave bit-identical visibilities and the same
  ``scientific_sha256`` offline and online, with files cached and the network
  blocked. Their ``provenance_sha256`` differs. VizieR and CASDA loads are
  still refused offline.
- **Only the services' own hosts are probed.** RadioSim no longer connects to
  8.8.8.8. ``Simulator.setup()`` probes the hosts its sky sources ask (none
  for a run without a network source), and each loader probes its own host.
  The pygdsm host is now ``apps.datacentral.org.au``, which pygdsm asks first,
  instead of its fallback ``zenodo.org``; the Haslam map's is
  ``lambda.gsfc.nasa.gov``. ``radiosim status`` has no "Internet" row.
  ``NetworkStatus.internet`` says whether any probed service host answered and
  is ``None`` when none was probed; ``is_online()`` probes the services with a
  fixed host until one answers.
- **HTTP error statuses are named.** A VizieR or CASDA answer with an error
  status (404, 503, ...) is reported as, for example, ``HTTP status 404 (Not
  Found)``, and no longer as a possible schema change. CASDA's 400, which a
  TAP server gives for a query it cannot run, still mentions the schema.
  ``get_catalog_columns`` names the status too, where it said "No tables
  returned".

Changed (diffuse loaders)
^^^^^^^^^^^^^^^^^^^^^^^^^

- **pygdsm loads state their conventions (breaking).** ``haslam`` requires
  ``haslam_spectral_index`` (pygdsm's built-in -2.6 is no longer applied
  silently; -2.5 against -2.6 is a factor 0.81 at 50 MHz) and refuses it for
  other models. ``cmb_brightness`` is required when ``include_cmb`` adds the
  CMB and, for ``haslam`` and ``lfsm``, always, because pygdsm removes 2.725 K
  from those templates. It takes three values, with ``x = h nu / (k T0)``:
  ``rayleigh_jeans`` (``T0 x / (e^x - 1)``, CODATA 2018), ``thermodynamic``
  (``T0`` itself) and ``linearized`` (``T0 x^2 e^x / (e^x - 1)^2``).
  ``thermodynamic`` is what pygdsm's GSM2008 ``include_cmb`` adds and what it
  removes from Haslam and LFSM; ``linearized`` is what its GSM2016
  ``include_cmb`` adds (2.1795 K at 94 GHz, 2.6625 K at 30 GHz). On the
  parent ``include_cmb`` used pygdsm's own form for each model; the
  thermodynamic 2.725 K exceeds the CMB's Rayleigh-Jeans brightness by 0.24 mK
  at 10 MHz, 3.6 mK at 150 MHz, 9.8 mK at 408 MHz and 1.66 K at 94 GHz
  (closed form; also the median difference over the map at 10 and 150 MHz on
  gsm2008, haslam and lfsm, 408 MHz on lfsm, 94 GHz on gsm2008). Under
  ``rayleigh_jeans`` or ``linearized`` RadioSim also replaces the 2.725 K
  pygdsm removed by that form's brightness. RadioSim now adds the CMB itself
  and never passes ``include_cmb`` to pygdsm. Every pygdsm model refuses
  frequencies outside its registry range, and ``radiosim validate`` reports
  it; the parent loaded Haslam at 1 MHz and 200 GHz and validated LFSM at
  450 MHz. Configs, ``realistic_foreground`` ``diffuse_kwargs`` and
  ``configs/realistic_foreground_example.yaml`` (now ``-2.6`` and
  ``rayleigh_jeans``) state both fields.
- **GSM2016 in float64 with CODATA constants.** The loader sums pygdsm's
  GSM2016 PCA itself in float64 and converts MJy/sr to K_RJ with CODATA 2018.
  On the parent the map was pygdsm's float32 output (5.96e-8 relative, at most
  4.9 K on the 10 MHz map at NSIDE 1024) converted with pygdsm's truncated
  ``k`` and ``c``, a -3.78e-6 relative bias (median over the map at 10 MHz,
  150 MHz, 1 GHz and 100 GHz). The frequency is converted to GHz through
  astropy units, as pygdsm does (``150e6 / 1e9`` differs in the last bit and
  moved 2 of 12.6 million pixels by one float32 ulp at 150 MHz, cubic);
  ``np.single`` of the new sum equals pygdsm's ``generate`` bit for bit in
  all 60 cases measured (hi and low resolution, pchip and cubic, 15
  frequencies from 10 MHz to 5 THz).
- **PySM3 CMB presets.** The monopole convention no longer comes from the
  first letter of a preset: ``co1``-``co3`` (CO lines) and ``cib1`` were
  labelled ``absolute_with_cmb``. No PySM3 preset carries the CMB monopole;
  ``c1``-``c4`` (classes ``CMBLensed``, ``CMBMap``, ``WebSkyCMB``) alone are
  ``mean_subtracted``, any other load ``absolute_no_cmb``, with a note naming
  the CMB anisotropy presets. The ``realistic_foreground`` refusal of
  ``include_cmb`` with ``pysm3`` no longer suggests adding ``c1`` for the
  monopole. A CMB-only load is therefore refused by the combination beside an
  absolute model; the user guide says how to relabel it.
- **PySM3 precision in provenance.** A ``pysm3`` load's notes name the PySM3
  release and count how many of its emitted values are exact float32
  numbers; when all are, the load is float32-limited (about 6e-8 relative).
  On 3.4.0 all ``s1``, ``d1`` and ``s1`` + ``c1`` values are, and no ``c1``
  value is. PySM3's changelog lists double-precision model evaluation under
  3.4.1 (galsci/pysm pull request 196), which is now the minimum version.
- **Q/U rotation needs healpy's pixel weights.** From NSIDE 32,
  ``rotate_linear_polarization`` (the polarized ``icrs`` route of ``pysm3``)
  raises ``PixelWeightsUnavailableError`` when healpy's weight file is neither
  cached nor fetchable, instead of rotating without weights. Under the
  offline policy the lookup reads the cache only and makes no network
  attempt. Dropping the weights moved the result, as max|unweighted -
  weighted| over max|weighted| on PySM3 3.4.0 ``s1`` at 150 MHz, Galactic to
  ICRS, by 5.1e-3 (Q) and 5.2e-3 (U) at working and output NSIDE 64, and by
  1.7e-3 and 1.9e-3 at working NSIDE 64 with output NSIDE 32. Below NSIDE 32
  (no published file) the rotation runs unweighted with no lookup. With the
  weight files cached, the output is unchanged bit for bit (``s1``, NSIDE 32
  out, working NSIDE 64 and 16).

Added
^^^^^

- **The shipped configurations put HERA at 1051.69 m.** The four files in
  ``configs/`` gave the site a height of 1073 m and now give 1051.69 m, the
  value in pyuvdata's registry. Longitude and latitude are unchanged. The
  largest visibility change, relative to the largest visibility of the run,
  is 8.4e-11 for ``config.yaml``, 1.4e-10 for
  ``receptor_circular_example.yaml`` and 2.6e-10 for
  ``hybrid_sky_example.yaml``; ``realistic_foreground_example.yaml`` needs a
  download and was not compared. ``scientific_sha256`` of every run changes,
  because it hashes the site. The tests that used 1073 m as the height of
  HERA use 1051.69 m too. The pins that moved were re-measured on osx-arm64
  only; with 1073 m the earlier values reproduce there.

- **A required time convention for complex BeamFITS samples (breaking).** A
  ``kind: fits`` beam block takes ``time_convention: exp_plus_i_omega_t`` or
  ``exp_minus_i_omega_t``. BeamFITS has no field for the sign of the time
  dependence its phases follow; RadioSim read every file as the first without
  saying so. A file with any complex sample is now refused without the field,
  under both normalizations, and the message names both readings
  (``BeamTimeConventionError``). A file whose samples are all real is refused
  with it, because the two readings give the same cube bytes there.
  ``exp_minus_i_omega_t`` conjugates RadioSim's private copy as the last step of
  loading, so the ``mmode`` solver gets the same beam. Checked against an oracle
  built from real waveforms, dipoles and time delays and one Fourier transform:
  for a partly polarized source and a shared full-efield file of two delayed,
  leaky dipoles, at 100 to 130 MHz, files written in either convention give its
  visibilities to ``6.6e-5`` of the largest one on a one-degree grid (``1.3e-5``
  on a half-degree grid) and are off by 0.22 under the other reading. For scalar
  ``peak`` files, with one antenna delayed by 1.7 ns, the figures are ``4.9e-16``
  and 1.97. Cubes of complex files do not change under ``exp_plus_i_omega_t``;
  their ``scientific_sha256`` and ``provenance_sha256`` do, because the value is
  recorded. Three documents with real files kept cube bytes and both digests.
- **More full-efield BeamFITS files.** ``file_normalization: solid_angle``
  accepts a file normalized by its beam solid angle and divides each channel by
  its full-grid maximum, as ``physical`` does; a quadrupolar test beam so labelled
  gives the response of its ``peak`` form to ``2e-15`` absolute. Feed rows are
  matched by label, so ``(y, x)`` and ``(l, r)`` files load, with a response
  identical to the ``(x, y)`` and ``(r, l)`` ones. A ``single_feed`` antenna may
  use a full-efield file with one feed or two and reads the row of its label:
  for ``x``, ``y``, ``r`` and ``l`` feeds, rotated and not, ``c E`` equals the
  analytic row of the beam to ``1e-14`` at the probe directions, and a run with
  one ``x`` antenna gives the all-dual run's formed products to ``1e-14`` of the
  largest visibility. The file and the receptor must agree on label and angle,
  and an ellipse other than the label's ideal one is refused
  (``UnsupportedFeedGeometryError``). Power beams, HEALPix and orthoslant grids,
  phased arrays, three-component fields and mixed feed pairs stay refused, and
  each message now says why. Four BeamFITS documents (linear, circular rotated 31
  degrees, ``physical`` with a zenith tolerance, scalar ``peak``) and a
  ``short_dipole`` one keep the cube bytes, both digests and the beam snapshot of
  the parent commit.
- **Receptors that vary with frequency.** In ``receptors.*.feeds`` and
  ``receptors.*.single_feed``, ``orientation_deg`` and ``ellipticity_deg`` may be
  lists over a ``frequency_table`` with ``frequencies_hz`` and a required
  ``interpolation``: ``exact``, ``linear_angles`` or ``linear_response`` (the
  complex response row, rescaled to unit norm). A channel outside the table is
  refused (``ReceptorFrequencyTableError``) unless ``outside_table:
  hold_edge_value`` is stated. ``C`` is evaluated per channel, ``H`` stays
  ``I2``, and a squinted beam uses the feeds of its own channel. Measured at
  five channels (two on table edges, one on an inner table frequency, two
  between) with two different tabulated pairs on one baseline, a polarized
  zenith source and a unit beam (Stokes ``2, 0.3, -0.25, 0.15``): both
  direct-sum solvers agree with a hand-written ``V = C_p(nu) B C_q(nu)^H`` to
  ``2e-15`` absolute under both linear rules; Dask is bit-identical to NumPy and
  JAX-CPU within ``rtol=1e-12``. For those feeds the two rules' ``C`` differ by
  up to ``0.012`` per element half way between table frequencies. A table of
  equal values gives the cube bytes of the untabulated document (a ``feeds`` pair
  and a single ``r`` feed, three channels, both linear rules). Eight documents
  without a table (default linear, circular, mixed, squinted linear, general
  pair, squinted general pair, single feed, pair with single feed), each with a
  polarized sky, keep the cube bytes, ``scientific_sha256``,
  ``provenance_sha256`` and ``receptor_sha256`` of the parent commit. The table
  enters ``receptor_sha256``, the result's receptor projection and
  ``receptors/feed_geometry_json``. Full-efield beams, the pyuvdata exports
  (``UnsupportedFeedGeometryError``) and ``mmode`` (code
  ``mmode_receptor_frequency_table``) refuse it.
- **Breaking:** a ``rime`` run whose point catalogue has a Gaussian source must
  state ``visibility.gaussian_source_model``; setup refuses it otherwise
  (``gaussian_source_model_required``). ``flat_envelope`` is the former
  behaviour, with the same digests: the point visibility times the Fourier
  transform of the Gaussian on its tangent plane. ``sphere_exact`` is new: it
  integrates the Gaussian over the sphere, with the fringe and its ``w`` term,
  the Jones chain and the horizon evaluated at every node of a quadrature. Its
  sky is the one ``mmode`` integrates, so both solvers can run the same model.
  Against a sum of 14641 delta sources drawn on the sphere and moved by Astropy
  (1 Jy, unit beam, baselines up to 8.9 km, 100 and 160 MHz, two samples) it
  agrees to 1.1e-12 in ``V_XX`` for sources of 150" x 60", 75" x 30" and
  60" x 0"; the flat envelope is off by 1.02e-4 and 3.8e-5 for the first two.
  Under a test beam that falls to ``1/e`` at 0.4 rad from the zenith, a 2 x 1
  degree source on baselines up to 24 m agrees to 2.1e-16 where the flat
  envelope is off by 3.9e-3 of 5.1e-2. The per-axis quadrature error on a
  fringe is bounded by 2**-60 of the flux; a source cut by the horizon is the
  exception (see the sky-model guide). A ``healpix_map`` document must leave the
  field out, and ``mmode`` refuses ``flat_envelope``. ``calculate_visibility``,
  ``RIMESimulator.calculate_visibilities`` and ``core.hybrid.solve_sky`` take
  ``gaussian_source_model`` and need it when a source is Gaussian.

- **Breaking:** a ``rime`` document whose ``visibility.sky_representation`` is
  ``healpix_map`` or ``hybrid`` must state ``visibility.healpix_pixel_measure``.
  The direct sum moves each pixel centre to its apparent direction, and the
  solver used to keep the catalogue pixel area without saying so.
  ``catalogue_flux`` keeps that behaviour, bit for bit: the map is a set of
  fluxes attached to moving points. ``apparent_brightness`` treats the map as a
  brightness field and multiplies each pixel's flux (all four Stokes
  parameters, Rayleigh-Jeans or Planck, Jy or K.sr) by the ratio ``J`` of its
  apparent to its catalogue solid angle at that sample, ``J = (1 - k) /
  (gamma^2 (1 + n.beta)^2)`` to first order in the solar deflection ``k``
  (2e-8). At HERA on 2025-01-01 and 2025-07-01 ``|J - 1|`` reaches 2.04e-4 and
  1.95e-4 over 2000 random directions, and ``J`` agrees with a finite
  difference of the Astropy transform to 2.3e-10. The field is refused with
  ``point_sources``, where no pixel is solved; ``mmode`` keeps the catalogue
  area and refuses ``apparent_brightness``. ``calculate_visibility_healpix``
  takes a required ``pixel_measure``, ``core.hybrid.solve_sky`` a
  ``healpix_pixel_measure``, and ``radiosim simulate`` a
  ``--healpix-pixel-measure`` for a HEALPix sky model. Neither reading applies
  the Doppler change of the brightness itself, which is of the same order. On
  one four-antenna layout (six cross baselines up to 923 m, six samples 600 s
  apart, 120 and 150 MHz, 200 random sources binned at nside 16) the two
  cubes differ by 9.0e-5 of the largest visibility.

- **m-mode: stationary Jones terms, squint, pointing offsets and internal noise
  solves (breaking; every m-mode** ``scientific_sha256`` **moves).**
  ``execution.simulator: mmode`` takes ``G``, ``B``, ``Rc``, ``Kd``, ``X``, ``D``,
  ``T``, ``Z``, ``M`` and the bandwidth half of ``Q`` wherever they are fixed to the
  antennas or to the ground over the run, through the direct solver's own term
  objects and chain order, plus ``beams.squint`` and ``beams.pointing`` (full-efield
  beams included). Kinds that change with time are refused by their own codes
  (``mmode_static_gain``, ``mmode_time_smearing``, ``mmode_ionosphere_drift``,
  ``mmode_ionosphere_ionex``, ``mmode_ionosphere_field_epoch``); the config-time
  gain rule, which read only the array-wide ``time_model``, now also reads the
  per-antenna ones and ``fluctuation``. ``T`` is
  refused for a sky that reaches the horizon (``mmode_troposphere_horizon``). Below
  the lowest elevation a visible source reaches, the kernel of ``T``, ``Z`` and a
  displaced beam is continued by a smooth fold of the direction; at and above it
  the direction is unchanged bit for bit. Measured on three antennas
  (baselines of 3.4 to 4 m, 2.5 m dishes) and two polarized circumpolar sources
  above 35 degrees: with the horizon left out, at 50 and 60 MHz, the terms measured were within
  8.9e-6 of ``rime`` (averaged over each exposure; fraction of the largest
  visibility), against 6.2e-6 for the same fixture without them, except constant IONEX
  maps at 1.2e-4. Through the certificate and
  the gate at 50 MHz, ``lmax = 16``, ``quadrature_nside = 16``, ten runs passed and differed
  from ``rime`` by 2.2 to 2.7 per cent, equal to the recorded tier-2 deficit to 3.0e-6;
  at ``quadrature_nside = 8`` tier 1a refused each run with ``T``, ``Z``, squint or a tilt.
  No gate limit changed. A cross-only selection with
  ``sky_temperature: run_autocorrelations``, and the correlated noise models, now
  run under ``mmode``: the missing pairs are solved in a second m-mode solve and not
  published. The input identity of a run with Jones terms names each term's
  recorded configuration (it named the class only, which no run could reach).
  ``beams.model.offset_reflector``, general feed pairs, single feeds and tracked phase
  centres stay refused. The stored m-mode characterization observations, stale
  since four earlier merges, are re-measured, and each family run is now compared
  with them.

- **m-mode: HEALPix and hybrid skies, every point spectrum, and four harmonic
  fixes (breaking; every m-mode** ``scientific_sha256`` **moves).**
  ``execution.simulator: mmode`` now integrates ``healpix_map`` and ``hybrid``
  skies: every stored pixel with a non-zero Stokes value is a delta function at
  its centre carrying its flux density, converted per channel as the ``rime``
  HEALPix solver converts it (the model's ``brightness_conversion`` for Stokes
  I, Rayleigh-Jeans for Q, U and V, the whole-map ``T > 0`` rule under
  ``planck``), in canonical RING order for RING, NEST and sparse maps alike,
  with Q and U carried from the map's ``icrs`` or ``galactic`` basis into the
  frozen ``CIRS(t0)`` one; point and pixel coefficients are added before the
  transfer product. Sampled, log-polynomial and ordinary-polynomial point
  spectra are evaluated by the ``rime`` point solver's own steps
  (``tabulate_source_arrays``, then ``evaluate_point_flux_at_freq``).
  ``mmode_public_components`` and ``mmode_public_spectrum`` are removed; the
  frame certificate and the truncation gate decide such runs as they decide
  point ones. A run that passes may still differ from ``rime`` by per cents,
  because tier 2 has no absolute bound. Measured as the largest
  ``|V_mmode - V_rime|`` over the largest ``|V_rime|`` of the run, with ``rime``
  averaged over each exposure (three antennas, baselines of 3.4 to 4 m, 50 and
  60 MHz, a full sidereal day, ``lmax = 16``, ``mmax = 15``,
  ``quadrature_nside = 8``): maps that are zero north of declination -62 deg
  passed the gate and differed by 1.51 to 2.06 per cent at map ``nside = 4``
  (11 or 12 non-zero pixels; scalar RING and ``planck`` sparse 1.52, polarized
  sparse 1.51, polarized Galactic NEST 2.06, hybrid with two point sources
  1.52 scalar and 1.51 polarized) and by 0.71 to 0.74 per cent at map
  ``nside = 8`` (40 or 46 non-zero pixels). Two point sources alone differed by
  9.7 per cent unpolarized, which passed, and by 8.6 to 8.7 per cent polarized
  (``ludwig3``; power-law, sampled and polynomial spectra), which the gate
  refused at tier 1a. In every case the difference equals the gate's recorded
  tier-2 deficit to within 2e-6 of the largest visibility. The one
  full-sky map measured (``nside = 4``) was refused by
  the frame certificate (``cube_max`` 1.1e3 Jy against a 7.5e-2 Jy limit).
  New config rule ``mmode_quadrature_azimuth``: ``mmax`` must be below
  ``2 * quadrature_nside``. On the ``nside = 8`` transfer grid the overlap of
  ``Y_{16,16}`` and ``Y_{16,-16}`` was ``1.0000000000000029`` (exactly ``0`` on
  the sphere), so ``lmax = mmax = 16`` there projected two modes onto one; the
  characterization families moved to ``mmax = 15``, and ``qcheck`` is now
  ``next_power_of_two(max(2 * quadrature_nside, lcheck // 2 + 1))``, which states
  ``lcheck < 2 * qcheck`` directly; it changes one accepted pair,
  ``quadrature_nside = 4`` with ``lmax = 8`` (``qcheck`` 8 to 16).
  The harmonic seeds are carried as a mantissa
  and a binary exponent: the spin-2 Wigner seed was exactly ``0`` at
  ``|m| = 1000``, 1023 and 1024 (``theta = 0.7``) and raised ``OverflowError``
  at ``|m| = 1031`` and 1100, and the scalar column for ``m = 1000`` at ``theta = 0.3`` was
  zero at every ``l <= 4000``. Against Wigner's explicit sum in 1600 digits, for
  ``m`` of 1000 to 1100, ``theta`` of 0.4, 0.7 and 1.2 and ``l <= 2700``, the
  scalar and spin-2 columns now agree to 1.6e-13 of the column's largest value;
  relative to a single value the error reaches 3.7e-12 where that value is near
  a zero of the oscillation. Very small finite values move too: ``d^485_{2,200}``
  at ``theta = 3.09``, about 2e-161, was wrong by 4e-4 of itself and is now
  within 1e-13. The ``ut1_manifest`` states
  UT1 exposure edges (it carried the UTC ones under the UT1 label). The public
  coefficient functions of ``radiosim.core.mmode.sky`` refuse ``Q``/``U``
  declared in a catalogue basis (``icrs``, ``galactic``), which they expanded
  untransported, and take ``MMODE_EXPANSION_TANGENT_FRAME`` instead. The
  module and ``DirectGateRecord`` docstrings no longer claim a ``1e-8`` bound of
  the cube against the direct oracle or a tier-1a check of the shared
  pipeline. ``mmode_m1_scalar_only`` and
  ``MModeSimulator.validate_scalar_sky_payload``, which nothing called, are
  removed. See ``docs/migration_guide.md``.

- **Exact UTC time grid, full-precision ``start_time`` and a required
  exposure rule (breaking).** ``obs_time.start_time`` is read digit for digit:
  it used to be rounded to the millisecond before the grid was built
  (``2025-01-01T00:00:00.123456`` became ``.123``, 456 us early), and it is
  now an ISO-8601 UTC calendar timestamp with any number of fractional digits
  and an optional ``Z`` / ``+hh:mm`` / ``-hh:mm`` offset, converted exactly
  (the offset conversion used to truncate to microseconds). Other astropy
  spellings (year-day, ``J`` epochs) are refused with guidance. The canonical
  spelling in the result keeps every digit, with at least three. An ``mmode``
  run refuses a start finer than a millisecond
  (``mmode_start_time_resolution``), because its solver anchors the celestial
  frame at the millisecond. Each sample
  centre is now the exact instant -- decimal start plus an exact multiple of
  the cadence, on an exact TAI timeline through leap seconds -- rounded once to
  the nearest two-part Julian date (``jd1`` an integer, ``jd2`` in
  ``(-0.5, 0.5]``). On a one-day grid at 10 s cadence from
  2025-01-01T00:00:00, 6272 of 8640 centres used to be farther from the exact
  instant than that rounding allows, by up to 1.12e-11 s against a correctly
  rounded worst case of 2.38e-12 s; now none is. On the two shipped
  configurations the centres moved by at most 4.8e-12 s and, on osx-arm64, the
  visibility cubes stayed bit-identical; on linux-64 one of the 60 samples of
  ``config.yaml`` moved by 2.8e-13 of the peak, where that shift crosses a
  rounding step of ERFA's Earth rotation angle. Their ``scientific_sha256``,
  which hashes the time coordinates, moved. The new required ``obs_time.exposure_rule`` (no
  default) chooses the last sample when ``duration_seconds`` is not a whole
  number of cadences: ``full_cadence`` keeps every sample one cadence wide, the
  last running past the interval (the earlier behaviour), and ``clip_last``
  ends it at the end of the interval, with the remaining duration as its width
  and its centre the middle of that exposure. The width reaches the Q
  time-smearing term, the noise ``tau`` and every export's integration time.
  ``start_time`` is the centre of the first sample, now documented. The summary
  JSON used to publish "minimum of cadence_seconds and remaining observation
  duration" for every ``rime`` grid, which its uniform widths contradicted; it
  now publishes the grid's ``exposure_rule`` and its description, and the
  minimum and maximum width whenever the widths differ, the exact start as
  ``start_time_iso_utc``, and the first and last centre to the nanosecond
  instead of the millisecond. ``ObservationTimeGrid``
  gains ``exposure_rule`` (an m-mode grid records
  ``full_sidereal_exact_turn_edges``), ``build_observation_time_grid`` takes a
  required ``exposure_rule``, ``Simulator.from_parameters`` a required
  ``exposure_rule`` and ``radiosim simulate`` a required ``--exposure-rule``.
  UVFITS and Measurement Set times still pass through pyuvdata's one-part
  float64 Julian date, good to about 2e-5 s.

- **Catalogue positions, LoTSS sizes and NVSS polarization are stated
  choices.** Breaking: three required fields, none with a default (the
  migration guide says what keeps the former loads). ``position_frame``
  (``fk5`` or ``icrs``) on every VizieR catalogue but 3C: VizieR declares the
  J2000 columns of all 14 tables FK5 while the survey papers, in the parts
  read, say only J2000 or name no frame, and the loaders read them as ICRS
  without saying so. ``fk5`` rotates positions and position angles to ICRS, by
  7.3 to 31.7 mas on the 350 recorded rows (25 per table) and at most 32 mas
  anywhere. Rules written in a catalogue's own positions still compare those:
  compared after the rotation, 199 of the 638 WENSS main-survey rows that the
  polar survey supplies would have loaded a second time. ``source_sizes``
  (``intrinsic`` or ``none``) on LoTSS DR1 and DR2 loads the published
  deconvolved axes or points. ``linear_polarization`` (``catalogue`` or
  ``none``) on NVSS loads Stokes Q and U from ``polFlux`` and ``polPA``, or
  none; a row whose bias-subtracted ``polFlux`` is zero or negative loads
  unpolarized, and a positive one without an angle is refused. The load
  reports the rows each choice decided. The diffuse models' registry
  resolutions are those of the maps pygdsm loads: LFSM 3.0 deg (was 5 deg, now
  also the lower bound of its ``angular_resolution_rad``), GSM2016 56 arcmin
  below 10 GHz and 24 above, and GSM2008 per basemap (1, 2 and 5.1 deg),
  through ``DiffuseModelEntry.resolve_native_resolution_arcmin``, which the
  diffuse loader does not call yet. The nine earlier footprint assets are
  checked against a pixel hash in the registry when they load.

- **Survey footprints for VLSSr, LoTSS DR2, GLEAM and MALS.** Ten packaged
  footprints (NSIDE 256, ICRS) give these catalogues a coverage footprint, so a
  load reports ``PARTIAL_SKY`` with its footprint and fraction, and a
  combination that includes one reports the union of the footprints where it
  reported ``UNKNOWN``. Each comes from a citable source and records its source
  URL and SHA-256, the retrieval date (2026-12-11), its orders, the citation,
  and the exact and published areas; the registry pins each pixel list
  (``footprint_hpx_sha256``). ``vlssr``: the CDS HiPS MOC of the VLSSr images
  (order 10), 30,786.8 deg2 against the 9.38 sr (30,792.7 deg2) of Lane et al.
  2014; the images reach Dec -35.9 while the paper states the catalogue covers
  Dec > -30, so 976 deg2 (3.2%) of this footprint lies south of the catalogue's
  stated limit. ``lotss_dr2``: the MOC of the survey's own DR2 mosaic HiPS
  (order 14), 5,639.6 deg2 against 5,634. ``gleam_egc``, ``gleam_gal``,
  ``gleam_x_dr1`` and ``gleam_x_dr2``: the regions their papers state,
  24,657.5, 2,617.7, 1,445.3 and 12,893.4 deg2 against 24,831, 2,670, 1,447 and
  12,892 (the GLEAM EGC paper's own Galactic-plane row subtracts 4,776 deg2 for
  a band of 4,954). MALS: the union of each release's images about its 391
  pointings, per row selection: DR1 SPW2 and SPW9 (2,263.3 and 1,147.2 deg2;
  the paper counts 2,289 and 1,132 image by image), DR2 whole images (3,946.2
  against 4,344 counted image by image) and DR2 ``real_within_1.1deg`` (the
  1.1-deg circles, 1,427.0). A pixel is kept when any part of it overlaps the
  coverage, so the pixel areas exceed these by the partly covered edge pixels:
  0.2% (VLSSr) to 3.4% (GLEAM-X DR1) for the surveys, 19.1% to 33.9% for the
  small MALS images. Every row of the eight VizieR tables, read once from
  vizier.cfa.harvard.edu on 2026-12-11 (92,965 to 4,396,228 rows per table),
  lay inside its footprint; the tests keep only the rows nearest each boundary.
  A VizieR row selection may name its own footprint
  (``VizierRowSelection.footprint_asset``,
  ``VizierCatalogEntry.resolve_footprint_asset``); when one selection names a
  footprint every selection must, and the catalogue names none (both MALS
  releases), so a load never falls back to a footprint of other sky. A load
  checks the pixel list against the SHA-256 the asset stores and the one the
  registry records, and raises ``FootprintAssetIntegrityError`` naming the
  asset on a mismatch. ``scripts/generate_catalog_footprints.py`` rebuilds and
  checks them (``--moc-dir`` for the two MOC-derived ones). The
  realistic-foreground recipe's coverage with GLEAM and layers of different
  regions is now that union instead of ``UNKNOWN``.

- **Cross-simulator comparisons as optional environments.** Seven reference
  simulators the 2026-11 audit compared against outside the repository now
  have a module in ``tests/crossvalidation/`` and an optional pixi environment
  and task each: ``crossval-matvis``, ``crossval-fftvis``,
  ``crossval-africanus``, ``crossval-ehtim``, ``crossval-herasim``,
  ``crossval-casa`` and ``crossval-oskar`` (OSKAR is built from source by
  ``tests/crossvalidation/build_oskar.sh``, task ``crossval-oskar-build``). Each
  module states its convention mapping and bounds the residual by a floor
  derived for its case; on an Apple M1 Max the headline residuals
  (``max|ours - theirs| / max|theirs|``) were 1.1e-14 (matvis), 3.6e-14
  (fftvis), 2.0e-14 to 2.1e-14 (codex-africanus), about 5e-16 (eht-imaging),
  4.9e-16 (hera_sim), 8.4e-13 (OSKAR) and 9.6e-8 to 1.6e-7 (CASA, against
  complex64 Measurement Set data). None of these environments is part of
  ``default``, and the resolved packages of ``default``, ``py312``,
  ``crossval`` and ``gpu`` are unchanged; ``fftvis``, ``oskar`` and ``casa``
  have their own solve groups, and ``crossval-casa`` carries no JAX. On
  linux-64 (one AMD Ryzen 9 5900X) every module passes too, with headline
  residuals 1.3e-14, 3.3e-14, 3.0e-14 to 3.1e-14, 5.2e-16, 6.5e-16, 6.2e-13
  and 9.6e-8 to 1.6e-7 in the same order.

- **Two non-gating cross-validation jobs.** ``.github/workflows/crossval.yml``
  runs the ``pyuvsim`` comparison, the closed-form oracles and the slow tests
  that ``ci.yml`` deselects, weekly and by hand, never on a push or a pull
  request. ``tests/crossvalidation/checkpoint.sbatch`` runs all eight reference
  simulators as one Slurm job and writes a result file for each and a summary.
  Both classify a run with ``tests/crossvalidation/summarize_results.py``,
  which does not let a skipped or missing comparison count as a pass. The
  ``crossval`` environment has a task, ``pixi run -e crossval crossval``. The
  polarized ``pyuvsim`` comparison failed on linux-64: its check that pyuvsim's
  whole-sky run equals the sum of pyuvsim's one-source runs had a fixed 2e-15
  bound, but there NumPy's ``dot`` rounds the two fringe arguments one unit in
  the last place apart and the sums differ by 3.2e-14. The bound is now twice
  the derived fringe floor (3.8e-13). See "Cross-Validation Runs" in
  :doc:`contributing`.

- **Tighter cross-simulator bounds and three new oracles.** In
  ``tests/crossvalidation/``: the polarized pyuvsim comparison keeps the ``w``
  term of the fringe mapping (its UVFITS array is not exactly coplanar, up to
  9.2e-11 m of Up) and takes the frame-transport angle from a closed form
  (``crossval_shared.closed_form_transport``: the ERFA steps of astropy's
  ``AltAz`` path, tangents carried through light deflection and aberration by
  their invariance about each step's centre), which agrees with RadioSim's
  exact-derivative angle to 1.3e-15 rad (five sources, three epochs).  Its
  linear-polarization residual was 1.7e-8 against a 5e-10 bound with the old
  difference-quotient angle, a failure at ``9b180f6``; it is now 2.6e-14
  against 10 times a derived floor of 1.7e-13, intensity 3.1e-14 against
  10 x 3.1e-14.  codex-africanus uses the same closed form: 2.0e-14 to
  2.1e-14 (was 3.0e-13 to 4.3e-13; the old ``az_za`` bound 1.2e-10 is now
  2.4e-12).  eht-imaging's gain draw is now the same in every process (its
  hash seed shadowed by a SHA-256), residual 5.1e-16 against a derived
  worst-case floor of 1.4e-14; hera_sim is bounded element by element by a
  derived worst-case floor (headline 4.9e-16 against 2.9e-14, was 2.1e-13).
  New: CASA ``corrupt`` with ``parang`` on circular receptors against
  RadioSim's ``az_za`` (1.6e-7, complex64; at latitude 0, because casacore's
  ``AZEL`` zenith is geocentric, which moves CASA's angle 2.5e-3 rad at
  -30.7 deg); RadioSim's ``Q`` time envelope against the fringe averaged at
  astropy positions; circular beam squint against Uson and Cotton's two
  displaced Airy hands (2.1e-14 against 4.1e-12); and the open-waveguide
  H-plane factor against a quadrature of the TE10 aperture (8e-16 on a
  41-point grid, 7.3e-15 at 1e-3 from its removable singularity; bound 1.8e-14). Two of them
  found defects that other entries of this release fix: the ``Q`` envelope
  missed the averaged fringe by 3.2e-7 on a 9 km array with 1 s integrations
  (bound 3.5e-9; now 7.0e-11), and the open-waveguide formula cancelled near
  ``2 b sin(theta) / lambda = 1`` (4.5e-5 at a distance of 1e-12, bound
  1.8e-14; now 4.4e-16). All figures are from one run on an Apple M1 Max.

- **The Dask backend computes on Dask arrays, with a required chunking
  choice.** Until now ``execution.backend: dask`` and ``--backend dask`` ran
  plain NumPy: ``DaskBackend`` wrapped arrays only with ``use_dask_arrays=True``
  and nothing in the package set it (measured on the fixture document: all 81
  arrays the solver received were NumPy arrays). The flag is removed and the
  backend always uses Dask arrays; its ``asarray`` and ``xp.asarray`` keep a
  Dask input lazy instead of computing it, so a run builds one task graph that
  is computed once, when the cube is copied to the host. Breaking:
  ``backend: dask`` now requires ``execution.dask.chunks`` -- ``whole_array``
  (one chunk per array) or the largest chunk in bytes -- with no default,
  because the choice can change results; ``execution.dask`` is refused with any
  other backend (``dask_block_required`` / ``dask_block_forbidden``). The same
  choice is ``SimulationOverrides(dask_chunks=...)``, ``--dask-chunks`` on the
  command line (config mode and ``simulate``) and ``get_backend("dask",
  chunks=...)``, which raises without it. ``DaskBackend(use_dask_arrays=...)``
  raises with the replacement. The backend name, which
  ``result.backend.actual_backend`` records, now carries the choice
  (``dask-cpu[whole_array]``, ``dask-cpu[max_chunk_bytes=N]``); the block is in
  the resolved configuration echo and stays out of every dump when absent, so a
  document on another backend keeps its ``scientific_sha256`` and
  ``provenance_sha256`` (measured on the fixture document). A ``matmul`` keeps
  the two matrix axes of each operand in one chunk, and under ``whole_array``
  a ``matmul`` or ``sum`` sees one chunk: a polarized coherency stacked from its
  four components otherwise reached the contraction with split matrix axes and,
  with a ``D`` or ``X`` term, differed from NumPy by up to 2.4e-16 of ``max|V|``
  (measured before that change on 40-source point and HEALPix skies and the
  hybrid fixture). Measured after it, through the public path, on 12 cases
  (40-source point, 40-source ``nside: 8`` HEALPix and the hybrid fixture;
  unpolarized and polarized; without and with a ``jones:`` block of ``G``,
  ``B``, ``D``, ``X``, ``Rc``, ``Kd``, ``M``, ``Q``): ``whole_array`` and a
  4096-byte limit bit-identical to NumPy in all 12; a 64-byte limit
  bit-identical in the 4 hybrid cases and within 2.3e-16 to 5.5e-16 of
  ``max|V|`` in the other 8. One orientation timing, not a benchmark (M1 Max
  under load, 2000-source point sky): NumPy 0.12 s, Dask ``whole_array``
  1.33 s per ``Simulator.run()``. Under Dask, ``solver_seconds`` counts building
  the graph and ``host_transfer_seconds`` computing it.

- **Random, time-variable and file-read gains in G, B and Kd.** Optional,
  seeded and counter-addressed: ``jones.G.scatter`` (static draws on the
  amplitude and phase error), ``jones.G.fluctuation`` (a unit-variance
  Gaussian process with a stated ``correlation_time_hours``, multiplying the
  gain by ``(1 + sigma_a u_a(t)) exp(i sigma_phi u_phi(t))``: a stationary
  ``squared_exponential``, or an ``ornstein_uhlenbeck`` with a required
  ``sampling`` of ``exact``, a stationary OU sampled exactly at every time
  through a dyadic OU bridge between lattice nodes, or ``slot_hold``, a
  piecewise-constant process held on ``tau/16`` cells of absolute time, which
  is not stationary), ``jones.B.scatter`` (a
  multiplicative perturbation polynomial with ``complex`` or ``real`` drawn
  coefficients and required ``reference_frequency_hz`` and
  ``scale_frequency_hz``), and ``jones.Kd.scatter`` (a drawn delay error). A
  ``per_antenna`` ``G`` entry may now carry its own ``time_model``.
  ``jones.G.table`` multiplies ``G`` by per-antenna, per-feed, per-time and
  per-frequency complex gains read from a CSV file (header
  ``antenna_number,feed,time_mjd,frequency_hz,gain_real,gain_imag``, the
  noise tables' ``*`` and ``#`` rules) or a pyuvdata ``UVCal`` file, with
  required ``exact`` or ``linear`` interpolation per axis, a required complex
  rule (``real_imaginary`` or ``amplitude_phase``) when an axis is linear, and
  no extrapolation; a CSV table needs ``value_convention``, a UVCal table needs
  ``feed_jones``. The generator
  (``radiosim.jones-draws.philox4x32-10.box-muller.v1``) is the noise stage's
  Philox4x32-10 with its own key per term, counted by ``(stream, feed, antenna
  number, index)``; ``seed`` is required with no default and, with the
  generator name, enters ``jones_sha256``. A table enters it as the SHA-256 of
  its bytes, not its path. Measured: draws equal an independent scalar Philox
  and Box-Muller oracle to ``rtol 1e-14`` (4 counters); 2 x 100000 draws have
  mean, variance, fourth moment and cross-correlation within 5 sigma of a
  standard normal; process correlations at four lags match the closed form
  within ``5/sqrt(20000)``; ``squared_exponential`` matches
  ``exp(-dt^2/(2 tau^2))`` to 3.3e-16 at any phase; ``ornstein_uhlenbeck``
  under ``exact`` matches ``exp(-|dt|/tau)`` to 1.0e-15 at any phase and lag
  (exact linear forms, 21 phases x 1025 lags); under ``slot_hold`` it is exact
  between cell-aligned samples and off by up to ``1 - exp(-1/16) = 0.061``
  otherwise (at ``tau = 15 min``, a 10 s cadence holds one value for five or
  six integrations). A UVCal file whose one solution is given by
  ``time_range`` is constant in time and must cover the run. Draws are unchanged when
  another antenna or other time samples are removed (bit-identical, tested).
  Dask cubes are bit-identical to NumPy and JAX-CPU within ``rtol 1e-12`` for
  every new mode. A block that draws with zero variance is refused, and so is a
  table whose every value the run uses is exactly 1, whatever else ``G``
  holds. A document without the new fields gives the same cube,
  ``scientific_sha256``, ``provenance_sha256`` and ``jones_sha256`` as before
  (measured on the fixture with no ``jones:``, and with ``G``, ``B`` and
  ``Kd`` blocks). The m-mode solver still refuses every optional term.

- **Ionospheric Faraday rotation derived from the TEC.**
  ``jones.Z.faraday_from_tec`` computes ``RM = K_F sTEC B_par`` per antenna,
  direction and time from the block's own slant column (any ``tec`` kind) and
  the IGRF-14 field at the pierce point, positive toward the observer;
  ``K_F = e^3 / (8 pi^2 eps_0 m_e^2 c^3)`` from CODATA 2022. Required, with no
  default: ``field_model`` (``igrf14``), ``field_epoch`` (``observation_time``, or
  ``fixed`` at a decimal year), ``pierce_point_coordinates`` (``geocentric`` or
  ``geodetic``) and ``field_height`` (``screen_height`` or ``explicit``);
  ``slant_tec`` is asked only with the ``ionex`` ``modified_single_layer``
  mapping. ``faraday``, the configured rotation measure, is the other reading
  and is unchanged; a block takes one or the other. IAGA's coefficient table
  ships with the package (no new dependency). Measured: the field equals
  ``ppigrf`` 2.2.0 to 7e-11 nT at 40 random points at each of 1900.0, 1995.0,
  2020.0 and 2025.0 (between epochs ``ppigrf`` interpolates in days, the IGRF
  definition in decimal years, up to 0.13 nT apart in 2012 and 2026); an axial
  dipole over a uniform column equals its closed form to 1e-8; and the size and
  sense of the rotation equal those of a wave propagated through a magnetized
  electron gas at 1 GHz to 2e-5. A ``gradient`` screen accepts the frozen-flow
  ``drift`` with ``faraday_from_tec``, where it changes polarized visibilities.
  ``mmode`` refuses it like every optional Jones term. Documents without the
  block keep their cube and every fingerprint (six documents, with and without
  ``jones.Z``).

- **Ionosphere: turbulent screens, frozen flow and IONEX maps.** ``jones.Z.tec``
  gains two kinds. ``turbulent`` is a seeded von Karman or Kolmogorov
  vertical-TEC screen added to a background column; ``strength`` (``r0`` or
  ``diffractive_scale`` at a reference frequency, or ``differential_tec_rms``
  at a separation), ``outer_scale`` (``von_karman`` or ``kolmogorov`` with a
  largest scale), ``screen_plane`` (``ground_projected`` or ``shell``) and
  ``seed`` are required. The screen is a Fourier-mode sum evaluated exactly at
  every pierce point (no grid), drawn from Philox4x32-10 under its own key, so
  it does not depend on the backend, worker count, antennas or times of a run.
  The modelled band (``2 pi / L_max`` or ``0`` to ``2 pi / 1 m``) makes a
  Kolmogorov screen's structure function fall short of ``6.8839 (r/r0)^(5/3)``
  by ``0.6706 (2 pi r / L_max)^(1/3)`` to leading order: 2.7 % at 1 km and
  7.2 % at 20 km for ``L_max = 1e8 m``, 12.4 % at 1 km for ``1e6 m``. Over 800
  realisations with ``L_max = 1e6 m`` the mode sum equals that band-limited law
  to within 0.6 % +- 0.9 % at 50 m, 1 km and 3 km; a von Karman screen agrees
  with its closed form from 200 m to 40 km within four standard errors. An optional ``drift``
  translates it with frozen flow from a required ``reference_epoch_utc``; the
  velocity is ``east_north`` or ``speed_azimuth`` with a required
  ``azimuth_names: toward | from``. A ``gradient`` without a
  derived rotation measure takes no drift, because a translated linear gradient
  then changes no visibility (measured: 1.4e-12 relative on the fixture
  workload). ``ionex`` reads IONEX 1.x TEC and RMS maps with a
  reader in RadioSim; ``time_interpolation`` (``rotated_linear``, ``linear``,
  ``rotated_nearest``, ``nearest``) and ``spatial_interpolation``
  (``bilinear``, ``nearest``) are required, and so is ``slant_mapping``:
  ``thin_shell`` or ``modified_single_layer`` with a required ``height_km``
  and ``alpha`` (CODE uses 506.7 km and 0.9782). The pierce layer is the
  file's own, so ``shell_height_km`` is refused with it; the file enters
  ``jones_sha256`` by its SHA-256. The file's ``MAPPING FUNCTION`` record is
  recorded and does not gate the file (CODE's production maps say ``NONE``);
  height maps of zeros are read and recorded. Three-dimensional maps, height
  maps that are not zero, negative map values and runs outside the maps are
  refused. A CODE final map file (2025-01-01) was read and checked against
  values taken from its text by hand. Adding these kinds moved no cube,
  ``scientific_sha256``, ``provenance_sha256`` or ``jones_sha256`` of a document
  that does not use them (four documents: no ``jones``, ``constant`` with
  Faraday, ``gradient``, ``T`` with ``Z``); the TEC entry under "Changed" moves
  the three with ``Z``.

- **Troposphere from surface weather, with chromatic opacity (breaking for
  ``jones.T``).** ``jones.T`` takes ``surface_meteorology`` (total pressure,
  temperature, relative humidity, a required saturation formula --
  ``itu_r_p453_water``, ``itu_r_p453_ice`` or ``bolton_1980`` -- and a required
  temperature lapse rate) at the reference position and carries it to each
  antenna by the 1976 standard-atmosphere barometric formula. On a two-antenna
  layout at the test fixture's site (30.7 degrees South, 1073 m) with one
  antenna 100 m above the other (15 degrees Celsius, 1013.25 hPa, 6.5 K/km),
  the upper antenna's Saastamoinen zenith hydrostatic delay is 27.2 mm shorter;
  before, one pressure was used at every height and it was 0.065 mm longer. ``wet_model: saastamoinen`` computes
  Saastamoinen's wet delay from the same weather. Heights are each antenna's own
  WGS84 ellipsoidal height (at the fixture site, 7.83 m above the site height
  for an antenna 10 km East on the tangent plane, which site plus Up read as
  0 m) minus a required
  ``geoid_undulation_m``, wherever a height above sea level is read. The
  opacity is resolved per antenna and channel, from ITU-R P.676 (the Annex 1
  line-by-line specific attenuation and the P.676-12 Annex 2 equivalent heights,
  ``model: itu_r_p676_12_annex2``, refused outside 1-350 GHz, within 0.5 GHz of
  a line centre, above 10 km and below 5 degrees) or from a ``per_channel``
  table, and is carried to the slant path by the configured mapping function
  instead of ``1 / sin(el)`` (at 10 degrees, 45 degrees North, sea level, day
  28: Niell hydrostatic 5.556 against 5.759). The new module reproduces the
  ITU validation examples for P.676-12 (24 specific-attenuation frequencies, 64
  slant-path totals, 18 integrated-water-vapour zenith values) to their six
  printed decimals. ``surface_pressure_hpa`` and the scalar
  ``opacity.zenith_opacity`` are removed; inputs a model reads are required and
  inputs it does not read are refused. Gaseous emission is not modelled. A
  document without ``jones.T`` keeps its cube bytes and both fingerprints
  (checked on the fixture document with no ``jones:`` and with ``G`` and ``Z``).
  See ``docs/migration_guide.md``.
- **Thermal noise: OSKAR's noise realisation.** ``noise.generator`` takes a
  second value, ``oskar.philox4x32-10.box-muller.v1``, which draws the noise an
  OSKAR run (``pol_mode Full``) adds for the same seed, so that the two noisy
  cubes can be subtracted. ``noise.autocorrelations`` takes two values for it
  alone: ``oskar_noise_and_bias``, with OSKAR's mean of ``sqrt(2)`` times
  RadioSim's receiver bias, and ``oskar_noise_only``, which is what an OSKAR
  drift scan writes. Compared sample by sample with runs of OSKAR 2.12.3-dev on
  macOS arm64 (four stations with different rms, three channels, five times),
  every real and imaginary part agrees to 2 units in the last place in double
  precision, and to ``1.6e-7`` of the noise rms for a single-precision OSKAR run.
  The mode is not bit-for-bit: 1017 of 1 000 000 normals differ, by at most 2
  units in the last place, in the sine. What one OSKAR run cannot hold is refused
  with a named code: the two correlated models, ``sky_temperature:
  run_autocorrelations``, circular or unequal receptors, uneven channels,
  several channel widths or integration times, and a seed of ``2**32`` or more.
  A document that keeps ``radiosim.philox4x32-10.box-muller.v1`` keeps its noise.
  ``tests/crossvalidation/test_oskar_noise_comparison.py`` repeats the comparison
  where OSKAR is built. See ``docs/user_guide/thermal_noise.rst``.

- **Thermal noise: covariance between products and the strong-source term.**
  ``noise.model`` takes two new values. ``baseline_covariance`` gives the four
  correlations of one baseline the second moments of a correlator's noise,
  ``E[n_ij n_kl*] = R_ik R_jl* / N`` and ``E[n_ij n_kl] = R_il R_jk* / N``, with
  ``R`` the noiseless visibilities plus the receiver power, and keeps different
  baselines independent. ``array_covariance`` does the same between every two
  correlations of the array; the pairs the selection drops are solved internally
  and not published. Both include the strong-source term, which splits the
  variance unevenly between the real and imaginary parts. ``independent`` keeps
  its values, and the variance of each product, and so ``noise_sigma``, is the
  same under all three. Both accept unequal receptors on an antenna reported in
  another basis, which ``independent`` refuses; a published autocorrelation then
  has a receiver bias on its cross hands too. The noise record gains
  ``covariance`` under these models only; the covariance matrix itself is not
  stored. A coherence that is not positive definite is refused with
  ``noise_coherence_not_positive``, and ``mmode`` refuses ``array_covariance``
  with ``mmode_noise_internal_baselines`` when the selection drops a pair. Over
  200 000 cells, three antennas with a polarized sky and six different SEFDs,
  both moments of all 24 x 24 pairs of products agree with the formulas to 2.8
  standard errors, for both models and for a linear and a circular reported
  basis. A run with ``effective_area_m2: from_beam_solid_angle`` now logs one
  line before the beam integral, which can be long.

- **Thermal noise: separate receptors and an effective area from the beam.**
  A ``noise.receiver`` quantity may give the two receptors of one antenna their
  own values, as a receptor pair keyed by feed letter (``{x: ..., y: ...}`` or
  ``{r: ..., l: ...}``, each a number or a frequency table) inline, or through a
  ``receptor`` column in a table file (``antenna_number,receptor,frequency_hz,
  value``). A shared value stays the other form; a pair always gives both
  receptors, and one antenna takes one form or the other, never half of each.
  The letters must match the antenna's resolved basis
  (``noise_receptor_feed_mismatch``), and two different values on an antenna
  reported in another basis are refused
  (``noise_receptor_values_basis_transform``), because the reported products
  would then carry correlated noise. Correlation ``ab`` on baseline ``pq`` now
  uses ``P_pa P_qb`` with each receptor's own receiver power, and each
  parallel-hand auto carries its own receptor's bias.
  ``effective_area_m2: from_beam_solid_angle`` (with ``t_rx_k``) derives
  ``A_a = lambda^2 / Omega_a`` per antenna, receptor and channel, with
  ``Omega_a`` the integral of ``sum_j |(C E)_aj|^2`` over the visible
  hemisphere for the run's own beam and receptor matrix, the Ruze factor
  divided out (it is a uniform scale with the scattered power discarded) and
  tapers, squint, pointing and full-efield responses kept.
  The quadrature accepts at a relative ``1e-10`` change under separate
  doublings of the azimuth and zenith-angle resolution. A pointed or squinted
  beam is zero below the horizon of each frame it is sampled in, a great
  circle inside the visible sky; the rule splits exactly there (new
  ``BeamSystem.sampled_frame_zeniths`` gives those frames), so such a beam
  converges in seconds instead of being refused with
  ``noise_beam_area_unconverged``. With ``beams.aperture_physics`` the run
  requires ``noise.receiver.aperture_physics``: ``in_pattern`` integrates the
  modified pattern (sky and receiver power on one scale) and ``divided_out``
  the unmodified ideal aperture the pattern is normalized to (point-source
  signal-to-noise ratio right, as for Ruze); the two differed by 4.5 % for a
  0.2 central blockage and by -2.1 % for a 0.15 m Zernike defocus at 100 MHz
  (``noise_beam_area_aperture_choice_required``
  and ``noise_beam_area_aperture_choice_unused``). Against independent
  values: the short dipole's ``3 lambda^2 / (4 pi)`` to ``1.6e-15`` at
  150 MHz; a QUADPACK hemisphere integral of a uniform and a 10 dB Gaussian
  14 m aperture at 100 and 600 MHz to ``1.1e-13``; a QUADPACK integral of
  pointed (1 and 50 degrees off the zenith), squinted (1 and 4 degrees) and
  pointed-and-squinted 14 m apertures at 300 MHz to ``4.7e-15``; and the
  small-angle closed forms ``eta A_geo`` to at most ``0.032 lambda / D`` over
  ``D / lambda`` from 4.7 to 65 (the hemisphere and the infinite plane differ
  by a term of that order). ``Simulator.run`` now builds its plan through ``build_noise_plan``,
  and ``ThermalNoisePlan`` itself refuses a generator other than the
  implemented one (``noise_generator_unknown``), a receiver whose beam area is
  still pending and a missing internal autocorrelation. A receiver with one
  shared value per antenna keeps its noise record, so the pinned noisy digest
  of the hybrid test run is unchanged; a receiver with separate values records
  3-D ``(antenna, channel, receptor)`` lists with ``receptor_values:
  per_receptor`` and ``receptor_feeds``, and a beam-derived area adds
  ``effective_area_source`` and ``beam_area_quadrature``.
  ``resolve_receiver`` now requires ``receptor_feeds`` and
  ``native_is_output_basis``, ``ResolvedReceiver`` arrays are
  ``(antenna, channel, 2)``, and ``build_noise_plan`` takes the resolved
  receiver instead of resolving it.

- **Single-feed antennas.** ``receptors.default`` and each override may give
  ``single_feed`` (required ``label`` ``x``/``y``/``r``/``l``, ``handedness``,
  ``orientation_deg``, ``ellipticity_deg``) in place of a pair. ``C`` is the
  feed's response row in its label's slot and an exact zero row in the other;
  ``H = I2`` and ``output_basis`` must be the label's basis
  (``UnsupportedBasisTransformError`` otherwise). A product a baseline does not
  form is absent: ``flags`` ``True``, ``weights`` ``0``, value NaN, and with
  noise ``noise_sigma`` NaN; ``stokes_i()`` is NaN where a parallel hand is
  absent. Measured: both direct-sum solvers agree with a hand-written
  ``V = C_p B C_q^H`` (one-row ``C``) to ``2e-15`` absolute, at a zenith source
  with a unit beam (Stokes ``2, 0.3, -0.25, 0.15``), for all-``x``, ``x``/``y``
  (one ``optics``), elliptical ``r`` and single ``l`` with a dual circular
  antenna, point and HEALPix (every case measured 0); Dask bit-identical to
  NumPy, JAX-CPU within ``rtol=1e-12``. Six pair-only documents (default
  linear, circular rotated 23 degrees under ``az_za``, mixed reported in
  circular, squinted linear under ``ludwig3``, thermal noise, every ``G B Rc
  Kd X D T`` term), each with a polarized two-source sky, keep the cube bytes,
  flags, weights, ``scientific_sha256``, ``provenance_sha256`` and
  ``receptor_sha256`` of the parent commit. ``G``, ``B``,
  ``Rc``, ``Kd``, ``P``, ``T``, ``Z``, ``M`` and ``Q`` act on a single feed;
  a squinted single feed sees its own displaced beam (``E = d I2``). ``D`` and
  ``X``, a per-antenna override of the absent feed and an ``M`` entry other than
  ``1`` on an absent product are refused with the new ``SingleFeedTermError``;
  the ``short_dipole`` beam, the UVData, UVFITS and Measurement Set exports
  (``UnsupportedFeedGeometryError``) and the ``mmode`` solver (code
  ``mmode_single_feed``) refuse a single feed. HDF5 round-trips the cube,
  flags, weights and both digests; the summary JSON names the formed
  correlations.
- **The HDF5 receptor table carries the feed geometry.** A new
  ``receptors/feed_geometry_json`` dataset, written only when an antenna has a
  general pair or a single feed, holds each such antenna's ellipses and
  handedness; the result's receptor projection includes them, so a general
  pair's ``scientific_sha256`` now binds its ellipses directly (on one
  general-pair document the cube is unchanged and ``scientific_sha256`` and
  ``provenance_sha256`` move). Ideal-pair files keep their exact objects.
- **The squint inverse bound follows the beam precision.** A squinted general
  pair is refused when ``|det C|`` is below ``1e-9 * eps(dtype) / eps64`` for
  the beam's ``default`` complex dtype (``1e-9`` at ``complex128``, about
  ``0.54`` at ``complex64``); a pair with ``|det C| = sin 10 deg`` passes at
  ``double`` and is refused at ``single``.
- **General receptor feed pairs.** ``receptors.default`` and each override may
  give ``feeds`` in place of ``basis`` and ``feed_rotation_deg``: the product
  ``labels`` (``linear`` or ``circular``), a required ``handedness`` reading
  (``ieee`` and ``iau`` are the same reading, ``optics`` the opposite), and two
  feed ellipses (``orientation_deg``, ``ellipticity_deg`` in ``[-45, 45]``),
  so a feed pair may be elliptical, non-orthogonal or both. ``C`` is the pair's
  own response rows and ``H = I2``: the products are reported natively under
  the pair's labels, and another ``output_basis`` is refused
  (``UnsupportedBasisTransformError``). A pair whose feeds match the same
  polarization (``|det C| < 1e-9``) is refused (``DegenerateFeedPairError``).
  Measured on a two-antenna, one-baseline run with a polarized source at the
  zenith and a unit beam (Stokes ``2, 0.3, -0.25, 0.15``): both direct-sum
  solvers agree with a hand-written ``V = C_p B C_q^H`` to at most ``2e-15``
  absolute; Dask is bit-identical to NumPy and JAX-CPU within ``rtol=1e-12``.
  Ellipticity ``0`` and ``+-45`` reproduce the ideal linear and circular ``C``
  to at most ``4e-16`` per element. Four ideal-pair documents (default linear,
  circular rotated 23 degrees under ``az_za``, a mixed array reported in
  circular, a squinted linear beam), each with a polarized six-source sky, keep
  the cube bytes, ``scientific_sha256``, ``provenance_sha256`` and
  ``receptor_sha256`` of the parent commit.
- **The squinted beam composes with** ``C^-1``. For a general pair the
  squinted ``E`` is ``C^-1 D_b C``; ``C^dagger`` stood in for the inverse,
  which is exact only for a unitary ``C`` (for linear feeds at 80 and 0
  degrees and ``D_b = diag(0.9, 0.7)``, ``max|C E - D_b C|`` was ``0.15``). Ideal pairs keep ``C^dagger``.
- ``UnsupportedFeedGeometryError`` **now has raisers.** A general pair is
  refused by a full-efield beam (whose efield already is the feed response),
  the ``mmode`` solver (whose governed receptor cells rebuild an ideal ``C``),
  and the UVData, UVFITS and Measurement Set exports (whose feed metadata can
  record only an ideal feed). ``ReceptorConfigJones.is_unitary()`` is now
  computed from the matrices instead of returning ``True``.
- **Offset dual reflectors, conic and shaped (D17, row 30).** A new analytic
  beam, ``beams.model.kind: offset_dual_reflector``, traces an unblocked offset
  Gregorian or Cassegrain pair in geometrical optics and transforms its aperture
  field (amplitude, uniform phase, polarization turn). Every field is required,
  including ``compensation`` (``mizuguchi_dragone`` with a tilt tolerance, or
  ``not_claimed``) and ``shaping`` (``conic``, ``uniform``, ``uniform_gaussian``). A
  claimed but unmet Mizuguchi-Dragone condition is refused with the angle that
  meets it. Shaped surfaces are solved from the equal-path and ray-tube power
  conditions, not from a concentric mapping, so the cross-polarization shaping
  brings back is in the beam: up to 4.5 degrees of aperture rotation and a
  -29.5 dB peak for a uniform aperture on an 18 m design with a 55 degree cone and
  a 16 dB feed, where the generating conics have none. ``E = a I + b J`` as for
  ``offset_reflector``, so it works on every mount and receptor frame. The traced
  rays agree with an independent vector trace to 2e-14 m, and a tilted pair's
  response with a brute-force integration to 2e-13. Diffraction, spillover,
  struts and feed interaction are not modelled: against a physical-optics
  integration of the same geometry the boresight-normalized beam differed by 0.095
  to 0.028 of the peak for a compensated pair's subreflector 5 to 40 wavelengths
  across, and the diffraction cross-polarization it misses is -30 to -47 dB; those
  beams enter as BeamFITS files. Blocked pairs, ``beams.squint``,
  ``aperture_physics`` and ``mmode`` are refused. Six existing analytic-beam
  documents keep their cube, ``scientific_sha256`` and ``provenance_sha256``.
- **Analytic beam numerics (row 62).** ``numerical_illumination`` now
  integrates its Hankel transform with converged composite Gauss-Legendre
  panels (two successive panel doublings agree within 256 eps of the
  boresight-normalized response, else ``BeamSamplingDerivationError``) instead
  of a fixed 256-node trapezoid; on 144 cases against adaptive
  ``scipy.integrate.quad`` (three formulas, both patterns, prime focus and
  Cassegrain, D/lambda 7 to 1000) the largest error fell from 5.7e-5 to
  2.2e-16, and far-sidelobe values at D/lambda >= 233 no longer have the
  wrong sign. The old error grows with dish size and is largest at the far
  sidelobes: an independent check over D/lambda 3 to 600, with directions out
  to ``u = D/lambda``, measured it from 1.0e-5 at D/lambda 3 and 3.5e-5 at 100
  to 9.1e-3 at D/lambda 600 (``u = 508``); the new rule stays within 4.4e-16
  there. Whole-sky cost grows with D/lambda (0.6 s against 4 ms per 1000
  directions at D/lambda 1000, measured under heavy load); inside three
  half-power widths it is unchanged. The resolved model loses ``n_radial``.
  Every scalar analytic beam forms ``sin(theta)`` as ``cos(alt)`` instead of
  ``sin(fl(pi/2) - alt)``: the float64 Airy error at D/lambda 233 over 3000
  random altitudes fell from 1.57e-14 to 2.2e-16, and float32 ``sin(theta)``
  one ulp below the zenith was 58 % off. ``open_waveguide`` and
  ``dipole_ground_plane`` take a required ``form``:
  ``te10_ground_plane_bor1_v1`` (Balanis TE10 planes on a ground plane, with a
  new ``narrow_wall_over_lambda``) and ``short_dipole_bor1_v1`` reduce the E-
  and H-plane patterns to the BOR1 co-polar mean ``(E + H)/2`` (Kildal and
  Sipus 1995); ``geometric_mean_te10_v1`` and ``e_plane_element_v1`` keep the
  earlier forms. The waveguide H-plane is evaluated without its removable
  singularity (relative error at ``x = 1/2 + 2e-12`` from 2.1e-5 to a few
  ulp). ``compute_hpbw_numerical`` measures half power against the pattern's
  own peak and raises ``ValueError`` when there is no crossing or the peak is
  off boresight (it returned ``2 * search_range_rad``). At float32 the
  aperture support-leg saturation anchor is no longer lost: the float64 leg
  ratio is rounded to the working width before it is compared with the
  float32 panel breakpoints (the comparison is not done in float64), so the
  square-root panel is kept; no accuracy change was measurable above float32
  rounding. The commit that made this change is titled "keep the support-leg
  saturation anchor at float32", which should read: stop losing it at
  float32. The
  offset-reflector squint formula is now cited from Duan and Rahmat-Samii
  (1991) as printed by Uson and Cotton (2008, Eq. 1), with the (E)VLA check
  50.87 arcsec at 1.4 GHz; the bisector qualifier of its accuracy is stated.
  Analytic-beam cubes moved by at most 6.7e-15 of their peak on the pinned
  workloads (``rime`` and ``mmode``); a ``short_dipole`` document kept its cube, ``scientific_sha256``
  and ``provenance_sha256``, and the pinned full-efield BeamFITS workloads
  kept their cube digests.
- **Offset-reflector cross-polarization (D18, L3).** A ``circular_aperture``
  beam takes an optional ``offset_reflector`` block (convention
  ``adatia_rudge_squint_equivalent_v1``; ``system``, ``focal_length_m``,
  ``feed_tilt_deg``, ``aperture_centre_offset_m`` and
  ``offset_direction_position_angle_deg`` all required). The two circular
  hands are the authored pattern displaced by
  ``sin(delta) = lambda sin(theta_0) / (4 pi F)`` perpendicular to the plane
  of symmetry, composed as ``E = C_c^H diag(P_R, P_L) C_c``: a cross-polar
  lobe pair for linear receptors, a squint for circular ones. ``E`` commutes
  with rotations, so the block works on every mount and receptor frame. A zero
  tilt is rejected as the identity; a geometry whose aperture polarization
  rotation departs from linear by more than 0.1 of its largest value, an
  antenna that also carries ``beams.squint``, and ``mmode`` runs are refused.
  Measured against a physical-optics integration of the exact
  geometric-optics aperture field for 19 geometries (F/D 0.25 to 1.0,
  clearance 0 to 0.3 D, feed aimed at the rim bisector, 12 dB Gaussian feed
  taper, D/lambda 20 and 100): on the 10 the bound accepts, the closed form's
  circular squint angle was within 1.71 % and its peak linear cross-polar
  level within 0.12 dB of the integration. Documents without the block are
  unchanged.
- **Tracked phase centre.** ``visibility.phase_center`` with ``kind: tracked``
  phases both direct-sum solvers (point, HEALPix and hybrid) to a fixed right
  ascension and declination: ``K = exp(-2 pi i b.(s - s0(t)) / lambda)``, with
  ``s0(t)`` the coordinate carried through the same Astropy transform as the
  sources. ``frame`` (``icrs`` or ``fk5``), ``ra_deg``, ``dec_deg`` and ``name``
  are required, and ``equinox`` is required for ``fk5``. A document without
  the block, or with ``kind: zenith_drift``, keeps the fixed zenith drift and
  both fingerprints. ``Q`` measures its residual delay and fringe rate from
  ``s0(t)``; the beam and every direction-dependent term are unchanged, since
  a tracked phase centre is not a tracking pointing. In particular ``G``'s
  elevation curve stays fixed under a tracked centre: it follows the pointing,
  and the beam does not track, so the curve does not start to vary. The
  result carries a ``TrackedPhaseCenter`` and the solver convention
  ``radiosim.rime-tracked-phase-center.v1``; HDF5 stores it in its own exact
  ``phase_center/`` dataset set; UVFITS and Measurement Set exports undo the
  tracked phase with the solver's ``s0(t)`` and let pyuvdata phase to one
  sidereal catalogue entry in the stated frame; a Measurement Set export
  refuses an ``fk5`` centre at an equinox other than ``J2000.0`` up front,
  since casacore has no such ``PHASE_DIR`` reference (UVFITS writes it). An
  ``equinox`` that is not a Julian epoch, such as ``B1950``, is a config
  issue. ``execution.simulator: mmode``
  refuses the block at the config stage (``mmode_phase_center``). Measured on
  one four-antenna layout (six cross baselines up to 923 m, six samples 600 s
  apart, 120 and 150 MHz, unit beam): a source at an ICRS centre gives exactly
  ``F/2`` on both parallel hands; for six point sources the tracked cube equals
  the zenith-drift cube times the analytic rotation to 1.7e-12 Jy absolute
  (``|V|`` up to 7.9 Jy); for five unpolarized sources against pyuvsim 1.4.2 run
  unprojected and phased by pyuvdata 3.2.4, the zenith-drift cubes agree to
  2.2e-13 of the largest visibility, and the tracked XX and YY to 4.3e-10 on a
  grid float64 Julian dates hold exactly (nine samples 675 s = 2**-7 day
  apart from JD 2460676.5), a pointing difference of 8.8e-13 rad. On the
  600 s grid they agree to 1.0e-6: pyuvdata keeps sample times as one float64
  Julian date, which rounds them by up to 1.8e-5 s, and ``UVData.phase``
  computes the centre at the rounded times. UVFITS and Measurement Set
  exports are phased at those stored times, so on such a grid they differ
  from the solver cube by the same amount.
  The Measurement Set reader now reads a ``J2000`` ``PHASE_DIR`` reference as
  ``fk5`` and ``ICRS`` as ``icrs`` (it read both as ``icrs``).

- **The test session pins the BLAS kernel and NumPy's SIMD level.**
  ``tests/conftest.py`` sets ``OPENBLAS_CORETYPE`` and
  ``NPY_ENABLE_CPU_FEATURES`` before NumPy is imported and refuses to start a
  session whose loaded OpenBLAS core (``openblas_get_corename()``) or NumPy
  dispatch list differs (``tests/support/cpu_pin.py``): ``Haswell`` and AVX2/FMA
  on linux-64, ``Nehalem`` and SSE4.2 on osx-64 (the level Rosetta 2 reports),
  NumPy held at an Apple M1's targets on osx-arm64, whose OpenBLAS has one
  kernel. On linux-64 it also refuses a CPU without AVX2/FMA and a
  ``GLIBC_TUNABLES`` that sets ``glibc.cpu.hwcaps``. Measured on
  ``compute04`` (AMD Ryzen 9 5900X) against its native run, 31 tier-6 digests
  and 20 sky draws per Python environment: forcing ``Haswell`` moved nothing,
  ``Nehalem`` or ``Sandybridge`` moved 11 digests, NumPy at SSE4.2 moved 12,
  glibc's SSE2 libm variants moved 4 digests and 16 draws, 8 BLAS threads moved
  nothing. The forced ``Nehalem``/``Sandybridge`` kernels reproduce byte for byte
  the second linux-64-py311 value in six cells, so the unidentified "individual
  runner" axis of the tier-6 pins was, for those values, the OpenBLAS kernel; a
  third, AVX-512 class could not be run on this CPU. Under the pin each linux-64 cell holds one
  value: nine linux-64-py311 values of the unpinned classes were removed from
  those six cells, listed in the tier-6 module. The pin applies to the whole
  pytest session (``pixi run test``, ``python -m pytest``, every xdist worker,
  CI) and to nothing else: a simulation outside pytest runs the kernel and
  dispatch level of its CPU, and its cube can differ from the pinned digests at
  round-off. ``pyproject.toml`` disables zarr's pytest plugin (``-p no:zarr``),
  which imported NumPy before ``tests/conftest.py``.

- **Instrument resolution: exact sites and positions, MWA tile heights, mounts
  on local layouts (breaking).** A dataset's or known telescope's relative ECEF
  antenna vectors are rotated into ENU directly. They used to be added to the
  geocentric site position first, where float64 values are 9.3e-10 m apart:
  for 200 random positions within 3 km per axis at each of three sites the
  largest error of an ENU component against a 50-digit rotation was 1.3e-9 m
  and is now 9.3e-13 m. An explicit location within 1 m of the embedded one is
  still the origin and the vertical of the ENU frame, and the antennas stay in
  place: with a 0.5 m offset the baselines' ECEF vectors used to change by up
  to 8.4e-10 m and now change by up to 1.2e-12 m. The configured longitude,
  latitude and height are the resolved ones; read back from geocentric
  coordinates they differed by up to 2.3e-9 m in height and 8.5e-14 deg in
  longitude over 302 configured sites. An ``mwa_metafits`` source requires the
  new ``tile_height``:
  ``height_code`` reads ``Height`` as the MWA defines it (local Up plus the
  array centre's 377.8269 m, or the height above the ellipsoid where
  ``Height_Code`` is 0 or, without that column, the tile is named ``LB...``),
  and ``local_up`` takes it as the Up offset, as pyuvdata does and as RadioSim
  always did, which puts the tiles of a real file about 370 m above the array
  centre. ``instrument.mount_type`` and ``instrument.mount_overrides`` state
  the mounts of a ``radiosim``, ``casa_loc`` or ``mwa_metafits`` layout, which
  before only a dataset or known telescope could have.
  ``get_location_and_time`` without arguments returns the HERA site of
  pyuvdata's registry, 1051.69 m high instead of 1073 m. The HERA examples in
  the README, the documentation, the command-line help, ``examples/`` and the
  ``radiosim init`` template use that height too. The shipped example
  ``1101503312_metafits.fits`` has the columns and the ``INSTRUME`` card of a
  real metafits, so pyuvdata reads it; its tile positions are still made up.
  ``scientific_sha256`` hashes the resolved site, so it can move, under
  ``mmode`` too, without the visibilities: those of the two shipped
  configurations, the pinned noise run and the pinned point-source ``mmode``
  run did, and all their cubes are bit-identical.

- **Thermal noise.** A new optional ``noise:`` section adds thermal noise to
  the finished cube as a post-solve stage in ``Simulator.run()``, on the host in
  NumPy, for ``rime`` on point, HEALPix and hybrid skies, for every backend,
  and for ``mmode``. Per correlation ``E|n|^2 = P_pa P_qb / (dnu tau)`` in the
  ``sum`` convention, so a receptor's receiver power is ``SEFD/2`` and every
  per-correlation sigma is half the textbook ``avg`` value; Stokes I noise is
  ``SEFD / sqrt(2 dnu tau)`` in both. The receiver is a per-receptor SEFD in Jy
  or ``t_rx_k`` with ``effective_area_m2``, each a number, an inline
  per-antenna and per-frequency table (keyed by bare integer antenna numbers in
  YAML; a canonical text key such as ``"3"`` means the same antenna, and any
  other spelling, or ``3`` given together with ``"3"``, is refused), or a CSV
  file, mapped to
  the channels by an explicit ``exact`` or ``linear`` interpolation and never
  extrapolated.
  ``sky_temperature: run_autocorrelations`` adds the run's own noiseless
  parallel-hand autocorrelations to the receiver power, so the noise follows
  the sky through the run's beam; a cross-only selection has those
  autocorrelations solved internally, without a ``jones: M`` closure error
  (which has no autocorrelation entry), and not published.
  ``sky_temperature: excluded`` uses the receiver only. ``autocorrelations``
  chooses ``noise_and_receiver_bias`` (OSKAR) or ``receiver_bias_only``
  (hera_sim). ``bandwidth_factor`` scales the channel width. The generator
  (``radiosim.philox4x32-10.box-muller.v1``) is a NumPy Philox4x32-10, checked
  against the Random123 known answers, counted per ``(time index, channel
  index, antenna p, antenna q, product)``, so the noise does not depend on the
  backend, worker count, chunking or baseline selection. ``seed``,
  ``generator``, ``model``, ``receiver``, ``sky_temperature``,
  ``store_noiseless`` and ``weights_export`` are required, with no default. A
  result gains ``noise`` (the record), ``noise_sigma`` and
  ``noiseless_visibilities``; ``weights`` stay a sample count.
  ``scientific_sha256`` covers the noisy cube, the record and the sigma, and
  the record names ``noiseless_scientific_sha256``, the digest of the same run
  without noise. HDF5 gains an optional ``noise/`` group (schema stays
  ``5.0.0``). UVFITS and Measurement Set weights are the sample count or
  ``1/sigma_part^2`` of the file's own visibilities by ``weights_export``,
  where ``sigma_part`` is the sigma of one real or imaginary part (CASA's
  ``SIGMA``): ``noise_sigma / sqrt(2)`` where the noise is complex and
  ``noise_sigma`` on a real parallel-hand autocorrelation. A Measurement Set
  gets ``SIGMA_SPECTRUM`` and ``SIGMA`` from ``sigma_part`` directly, and under
  ``inverse_variance`` its row ``WEIGHT`` is exactly ``SIGMA^-2``. The
  projection record names the choice (``noise_weights_export``), and
  ``read_uvfits`` and ``read_measurement_set`` return it as
  ``StandardVisibilityData.weights_meaning`` and undo the ``avg`` factor
  ``1/4`` on inverse-variance weights. The summary JSON gains a ``noise``
  block. An ``mmode`` run that
  would need internal autocorrelations is refused with
  ``mmode_noise_internal_autocorrelations``. A document without ``noise:``
  keeps its ``scientific_sha256`` and ``provenance_sha256``, its summary and
  its HDF5 layout. See ``docs/user_guide/thermal_noise.rst``.

- **Full-efield BeamFITS: load electromagnetic-solver exports without
  converting them first.** Two opt-in fields on a ``kind: fits`` source,
  accepted only with ``normalization: uvbeam_peak_common_v1``:
  ``file_normalization: physical`` accepts a file labelled
  ``data_normalization: physical``, divides every intrinsic channel of
  RadioSim's private copy by its maximum over both vector axes, both feeds and
  the whole stored grid, and resets the bandpass to one;
  ``zenith_row_tolerance`` (a relative bound, at most ``0.1``) relaxes the
  de-spun zenith-row predicate and replaces the ``za = 0`` row by its de-spun
  azimuth mean. The file on disk is never changed. Before, the HERA CST dipole
  beam shipped with pyuvsim (``HERA_NicCST.beamfits``) and the HERA Vivaldi
  beam (``NF_HERA_Vivaldi_efield_beam_extrap_0.fits``) were refused, first by
  the zenith predicate (their de-spun zenith rows spread by ``1.3e-4`` and up
  to ``3.3e-3`` of the row scale, against the strict bound
  ``atol + rtol * scale``, which for ``complex128`` is
  ``1e-12 + 1e-10 * scale``) and then by
  ``data_normalization: physical``. With ``file_normalization: physical`` and
  ``zenith_row_tolerance: 0.001`` (NicCST) or ``0.005`` (Vivaldi, all 206
  channels from 45 to 250 MHz), both load, and a three-antenna run gives
  visibilities bit-identical to the same file converted beforehand with
  pyuvdata by the same recipe. The strict default is unchanged and its
  refusal now names the setting to author. Each authored setting enters the
  FITS ``definition_fingerprint``, the handler's scientific fingerprint, the
  beam snapshot and ``BeamFileProvenance`` (new optional fields
  ``file_normalization`` and ``zenith_row_tolerance``), and the
  resolved-configuration and configuration-snapshot echoes, so it moves both
  ``scientific_sha256`` and ``provenance_sha256``. A document that authors
  neither (or writes the default ``file_normalization: peak``) keeps its FITS
  ``definition_fingerprint``, handler scientific fingerprint, beam snapshot,
  both echoes, ``scientific_sha256`` and ``provenance_sha256``; measured on a
  ``peak`` FITS document against the previous ``main``, both result hashes
  are equal. Scalar ``normalization: peak`` still refuses such files,
  because their cross-polar terms are not zero.

- **Breaking: UVFITS writes an antenna written ``fixed``, with a warning**
  (queue row 143, owner answer R7-2: "allow it with warning"). This reverses
  the UVFITS refusal added by queue row 96 and moved before the run by queue
  row 142 (both below). An antenna is written ``fixed`` under
  ``receptors.frame`` ``ludwig3`` (a fixed mount, or an alt-az or Nasmyth dish
  parked at the zenith), with a full-efield beam (a fixed mount), and with a
  fixed mount when no frame is named. ``Simulator.check_result_format``,
  ``radiosim validate`` (for an instrument it resolves) and the UVFITS writer
  now give ``radiosim.io.standard_visibility.UvfitsFixedMountWarning``
  instead of raising ``FormatRepresentationError``. It says that pyuvdata
  writes ``MNTSTA`` 7 and reads it back as ``fixed``, while CASA 6.7.6
  ``importuvfits`` reads ``MNTSTA`` 7 as ``ALT-AZ+BWG-L``, so a file meant for
  CASA should be a Measurement Set (which records ``fixed``). One export gives
  one warning: ``check_result_format`` gives it when it was called for the
  run, and ``save`` then silences the writer's copy, as for
  ``UvfitsAntennaNumberWarning``; otherwise the writer gives it. Measured on
  three antennas, one 120 MHz channel, a 200 s sample, feed rotation 10
  degrees and parked angle 25 degrees, in five runs (``ludwig3`` on a fixed
  mount, on a parked alt-az dish and on a parked Nasmyth-right dish; a fixed
  mount with no frame and an unpolarized sky; ``short_dipole`` on a fixed
  mount): before, ``check_result_format`` and ``save`` refused all five; now
  each passes the check with one warning, saves with none more, and the
  file's ``AIPS AN`` table, read with Astropy, holds ``MNTSTA`` 7 for every
  antenna and ``POLAA``/``POLAB`` of 100/10, 125/35 and 215/125 degrees, the
  written angles exactly. pyuvdata 3.2.1 reads every antenna back as
  ``fixed`` with feed angles at most 4.1e-8 rad from the written ones, which
  is the float32 rounding of the radian values pyuvdata stores. In config
  mode, a ``ludwig3`` run on a ``uvfits`` dataset layout whose antennas are
  ``fixed`` gave one warning and wrote its file. Unchanged: the refusal of
  ``ludwig3`` with a pointing offset that moves the boresight (both formats)
  and the Measurement Set path. ``export_feed_failures`` loses its first
  argument (the format) and returns that one rule for both formats; new
  helpers ``uvfits_fixed_mount_antennas`` and ``warn_uvfits_fixed_mounts`` in
  the same module. For a dataset layout, the "Not checked" list of
  ``radiosim validate`` now reads "export feed metadata (a ludwig3 boresight
  moved by a pointing offset)" and, for UVFITS, also names "the UVFITS
  fixed-mount warning".

- **Guide for AI agents using RadioSim** (queue item 52, owner request):
  :doc:`agent_guide`, linked from the documentation index and the README, for
  an agent that writes, validates and runs configurations rather than
  changing the code (``AGENTS.md`` stays the developer guide). It covers
  ``radiosim init`` and ``radiosim validate`` and what ``validate`` leaves to
  setup, choosing ``rime`` or ``mmode``, running from the command line and
  from Python, reading the result and its provenance, and the catalogue
  caveats. It points at ``docs/generated/reference.json`` and the tables
  built from it instead of restating schema, loader or solver facts. Its
  commands and examples were run on 2026-12-05; the GLEAM ones need network
  access and asked the CfA VizieR mirror.

- **Catalogue health check** (queue row 53, owner request):
  ``tools/check_catalogue_health.py --vizier-host <host>`` asks VizieR and
  CASDA TAP, for every table a registered catalogue entry reads, whether the
  table and each column the loader reads still exist and are served with the
  type the loader code needs, and reports ``TABLE MISSING``, ``COLUMN
  MISSING`` and ``TYPE CHANGED`` lines with exit status 1 (2 when no drift
  was found but something could not be checked). It is driven by the loader
  registry metadata, also reports a network service no checker covers, and
  runs outside every test gate. On 2026-12-05 against the CfA VizieR mirror
  and CASDA it found all 23 tables (15 VizieR, 8 CASDA) as recorded; the
  RACS-Low table name read before ``5378712``
  (``casda.racs_dr1_sources_v2021_08_v01``) is reported ``TABLE MISSING``.
  How to run it is in :doc:`contributing`, "Catalogue Health Check".

- **Generated reference material** (queue row 51).
  ``python tools/generate_reference.py`` emits, as one JSON document, the
  input schema (``RadioSimConfig.model_json_schema()``), the sky-loader
  registry (names, aliases and the options each binds, representations,
  category, network services, every option with whether a load needs it
  -- from the loader signature, the catalogue-conventions check and the
  typed source models, and ``unknown`` where none says, since a ``None``
  default often means "must be stated" -- the loader's default and the typed
  config model's, each where it is not ``None`` (they differ for
  ``diffuse_sky`` ``nside``: 32 and 64), and the named VizieR row
  selections) and the solver support matrix
  (``rime`` and ``mmode``: declared capabilities, the config rules that tie
  a document to one solver, the run-time ``UnsupportedConfigError`` issues
  with their exact messages, the m-mode exception classes and limits). The
  rules are read from their call sites in the code, not restated. ``--write``
  rewrites ``docs/generated/`` (the JSON and six tables rendered from it
  alone), and ``--check`` exits 1 when those files differ from what the code
  emits; ``tests/unit/test_generated_reference.py`` fails in that case too.
  The two m-mode rejection tables in :doc:`user_guide/configuration` are now
  generated, and the pages gain generated tables of the top-level config
  sections, the registered loaders, their aliases and the VizieR row
  selections. The generated tables print each rejection's exact message
  rather than the earlier paraphrase. The config-rule table now also lists
  ``mmode_polarization_frame`` and names the solver each rule fires under:
  the hand-written one said every rule was rejected only under ``mmode``,
  while ``mmode_block_forbidden`` and ``rime_time_grid_required`` fire under
  ``rime``.

- **Breaking:** off-grid and out-of-band frequencies are refused on every path
  that reads a sampled spectrum or cube, by one RadioSim frequency-match rule,
  and resampling is a separate, explicit operation (owner decision D10; queue
  row 84). ``pyradiosky_file`` now restores the native point spectrum of a
  skyh5 file RadioSim wrote (queue row 141). See :doc:`migration_guide`.

  - **One match rule.** A requested frequency is a sample when they are at
    most ``sky_model.frequency_match_tolerance_hz`` apart (absolute, 1 Hz
    unless set, ``0`` for exact equality; recorded in the run's resolved
    configuration). It replaces the nearest-channel lookup of point
    per-channel tables, HEALPix cubes (solver, hybrid path, point binning,
    plots), FITS cubes, ``materialize_point_sources_model`` and the
    ``healpix_map_to_point_arrays`` beneath it, and the reference channel of
    ``pyradiosky_file`` and ``skyh5_multifile`` point files
    (``reference_frequency_hz``), and the hidden relative slack of
    pyradiosky's ``full`` match and of ``skyh5_multifile``. A miss raises
    ``OffGridFrequencyError`` (a ``ValueError``) naming every missing
    frequency and the resampling rules; through ``Simulator.setup()`` a loader's
    miss arrives inside ``SkyLoadAggregateError``, whose message carries the
    same text. Measured on the parent: a table of 10 Jy at 100 MHz and 1 Jy at
    200 MHz returned 10.0 Jy at 140 MHz, 50 MHz and 100.0009 MHz, and 1.0 Jy
    at 400 MHz; three of those four lookups logged a warning, and the one 900
    Hz off a channel (100.0009 MHz) was silent, below the parent's warning
    threshold of max(1 kHz, 0.1 x channel spacing) = 10 MHz.
    ``healpix_map_to_point_arrays`` without ``freq_index`` converted the
    150 MHz Q plane of a 100/150/200 MHz cube at 170 MHz, and the 200 MHz
    plane at 400 MHz. A ``full`` point file with channels at 100, 110, 125 and
    150 MHz read with ``reference_frequency_hz`` 116 MHz gave the 110 MHz
    channel's 8.0 Jy labelled 116 MHz through ``pyradiosky_file`` (300 MHz:
    the 150 MHz channel's 2.0 Jy labelled 300 MHz), and silently took the
    110 MHz channel through ``skyh5_multifile``. A ``full`` HEALPix file and a
    ``skyh5_multifile`` set accepted a request 900 Hz off a 100 MHz channel.
    All of these now raise, and the per-lookup warning is gone.
  - **HEALPix-to-point mislabel fixed** (major 10). ``materialize_point_sources_model``
    converted the nearest channel's temperature at the requested frequency and
    labelled it so: on a ``T ~ nu^-2.5`` cube on [100, 200] MHz the flux was
    2.7557 times the true value at 150 MHz and 0.4953 times at 151 MHz. An
    off-grid request now raises; a matched channel is converted at, and
    labelled with, its own frequency (within 4 eps relative of the hand
    Rayleigh-Jeans formula in the 12 pixels tested).
  - **Hybrid path grid check.** ``prepare_sky_model`` puts every input's
    sampled spectra and cubes on the requested grid before combining, on
    every output representation. On the parent a hybrid combine accepted a
    cube on [100, 200] MHz for [140, 160] MHz requests (the solver then read
    the 100 MHz map at 140 MHz); it now raises. Matching samples are kept,
    labelled with the requested frequencies, and extra samples dropped.
  - **Explicit resampling.** ``resample_sky_frequencies(sky, frequencies,
    rule=..., extrapolate=False)`` (and ``frequency_resampling`` with
    ``frequency_extrapolation`` on a ``pyradiosky_file``, ``skyh5_multifile``
    or ``fits_image`` source in YAML) resamples point per-channel tables (Jy)
    and HEALPix cubes (held kelvin) with a stated rule and records it in
    ``provenance.reader_conventions``: ``cubic`` (pyradiosky's ``subband``
    rule, ``scipy`` ``interp1d``; identical to pyradiosky ``at_frequencies``,
    difference 0, in 27 random subband skies measured), ``loglog`` (WODEN's
    list-spectrum rule, linear where a value is <= 0) or ``nearest`` (ties to
    the lower sample). There is no default rule; out of band needs
    ``frequency_extrapolation: true``.
  - **pyradiosky ``subband`` point files** are interpolated at load with
    pyradiosky's cubic rule when frequencies are given (the parent kept the
    file grid and then snapped), as pyuvsim does; a ``full`` point file is
    matched by the rule above. A ``subband`` file (point or HEALPix) asked out
    of band raises ``OffGridFrequencyError``; one of fewer than 4 channels
    asked at any frequency needs a declared ``loglog`` or ``nearest`` rule (the
    cubic rule needs 4 samples, in pyradiosky too). Read without frequencies,
    a ``subband`` HEALPix file now returns its stored planes unchanged instead
    of evaluating pyradiosky's spline at its own channels, so one of 1 to 3
    channels loads where the parent refused it.
  - **FITS images.** A cube's ``FREQ`` planes are matched by the rule (extra
    planes allowed; the parent ignored the requested frequencies and kept all
    planes). A 2-D image serves one observation channel as it is; several
    need ``image_spectrum: flat`` or ``image_spectrum: power_law`` with
    ``image_frequency_hz`` and ``image_spectral_index`` (the parent copied the
    same values to every channel).
  - **Native point spectrum through ``pyradiosky_file``** (row 141). A skyh5
    file written by ``save_skyh5`` with a piecewise spectrum, validity bounds,
    a polarization table or a rotation measure lost all four through
    ``pyradiosky_file`` with no warning (at 90 MHz the test source read
    I = 3.0096 Jy against 2.9160 Jy through ``load_skyh5``). They are now
    restored on the rows the flux limit and region keep, equal to
    ``load_skyh5``'s; a group that cannot be restored exactly (row count,
    spectral type, a polarization table in a non-ICRS file) is refused.

- **Breaking:** illumination beams say which kind of number their formula is,
  the dipole is normalized to its on-axis value, unphysical geometry is
  rejected, the analytical model reports its gap, and a Cassegrain second
  mirror shadows the centre of the dish (owner decision D17; queue row 98). See
  :doc:`migration_guide`.

  - **``illumination.pattern: feed | aperture`` is required**, with no default,
    on all three illumination kinds and both models. ``feed`` reads the formula
    as the pattern radiated from the focus and multiplies the dish field by the
    paraboloid space attenuation ``(1 + cos psi)/2``; ``aperture`` reads it as
    the dish field itself. For a horn with ``q = 1.15`` at ``f/D = 0.4`` the
    derived edge taper is 11.106 dB under ``feed`` and 8.241 dB under
    ``aperture``; at ``f/D = 0.43`` the two differ by 2.53 dB, Ulich's (1976)
    -2.5 dB. In two cases measured (horn and waveguide, prime focus, 200 angles
    each) ``aperture`` gives bit-identical numerical voltages and edge tapers to
    the previous code. The numerical model under ``feed`` agrees with a dense
    Gauss-Legendre transform of the space-attenuated dish field to 7.6e-6 on
    seven test angles, where the previous code was 3.7e-2 away.
  - **The dipole over a ground plane is divided by** ``sin(2 pi h)`` in both
    readings, so it is 1 on axis. At ``f/D = 0.4`` (``aperture``) the edge
    taper is 13.864 dB at ``h = 0.1`` and 3.545 dB at ``h = 0.4``, where the
    previous code realized 18.479 dB and 8.161 dB; ``h = 0.25`` is unchanged.
    The public ``dipole_ground_plane_illumination`` is normalized the same way.
  - **Bounds on the effective geometry.** ``height_wavelengths`` must be below
    0.5 (a null on axis), and the rim must lie below 90 degrees from the axis
    as seen from the focus: ``magnification * focal_ratio`` (Cassegrain) or
    ``focal_ratio`` (prime focus) above 0.25. At ``f/D = 0.25`` the previous
    analytical path returned a 372.9 dB edge taper without an error.
  - **``analytical_illumination`` rejects a rim at least as bright as the
    centre** and names ``numerical_illumination``, which accepts it: a dipole
    0.45 wavelengths high read as ``aperture`` at ``f/D = 0.4`` lights the rim
    2.55 dB above the centre.
  - **The analytical model reports its gap.** Each ``analytical_illumination``
    handler carries an ``illumination_gap`` record (``LoadedBeamHandlerState``,
    the run summary's ``beam`` snapshot and ``scientific_sha256``): the largest
    dish-field difference between the formula and the assumed profile, and the
    half-power widths of the two beams and their relative difference. For the
    horn above under ``feed`` with a Gaussian profile: 3.4e-3 and +0.094 %; for
    the 0.45-wavelength dipole under ``feed``: 0.83 and -2.1 %. Only
    ``analytical_illumination`` handlers carry the record; it adds no key to
    any other handler. In six cases measured (circular aperture with Gaussian,
    uniform, cosine and parabolic tapers; rectangular; elliptical) the handler
    snapshots equal the previous code's. ``numerical_illumination`` handler
    snapshots do change, through their fingerprints, because the resolved model
    now carries ``pattern``.
  - **Public provenance: ``LoadedBeamHandlerState`` gains a seventh field,**
    ``illumination_gap: AnalyticalIlluminationGap | None = None``, after
    ``voltage_feature_scale_by_frequency``; ``AnalyticalIlluminationGap`` is
    exported from ``radiosim.core.beam``. A ``None`` value is omitted from the
    snapshot, so it adds no key there. ``scientific_sha256`` hashes the beam
    snapshot: it changes for every ``analytical_illumination`` run, whose
    hashed beam record now holds the gap, and for every ``numerical_illumination``
    run through the fingerprints above. In two cases measured (the default
    circular Gaussian beam and a scalar BeamFITS beam, one channel, full run)
    it is identical to the previous code's.
  - **Cassegrain needs ``secondary_diameter_m``** and both models leave its
    central shadow unlit, normalized by the unblocked aperture as
    ``aperture_physics`` blockage is. The analytical ring is exact: with a
    uniform profile it equals the closed-form ring ``2[J1(x) - eps J1(eps x)]/x``
    to 1e-14 for four shadow ratios, and a Cassegrain horn beam agrees with a
    dense transform of its ring to 5.0e-16 for each of the three profiles. A second mirror at least as wide as
    an antenna is rejected with ``InvalidBeamGeometryError``; with
    ``aperture_physics.blockage`` the two central disks combine by set union.
    A ray trace through an explicit hyperboloid and paraboloid confirms the
    equivalent-paraboloid angle ``2 atan(rho / (2 M F))`` to 1e-12 rad and the
    space attenuation to 1e-7, in three geometries.

- **Breaking:** one dish body frame per mount type, a body-frame squint feed
  angle, named pointing-offset forms, and a separate squint convention for
  linear feeds (owner decision D18 and review item 5; queue row 99). See
  :doc:`migration_guide`.

  - **Squint no longer adds the boresight parallactic angle.**
    ``mechanical_feed_position_angle_deg`` is an angle in the dish body frame,
    where the displacement was always applied, so the old
    ``eta * psi_boresight`` term counted the dish's turn twice. On the
    two-antenna fixture (``delta_ref = 2`` deg at 150 MHz, max ``|dV|`` over
    max ``|V|``): an alt-az and a fixed dish at azimuth 90 deg, tilt 10 deg
    differed by 1.29 and now agree exactly (0.0); an alt-az dish at azimuth 0
    tilted ``+2e-4`` and ``-2e-4`` deg across the zenith differed by 0.714 and
    now by 1.9e-5, exactly what a fixed dish gives for the same pair. An unpointed alt-az or Nasmyth dish
    with squint is no longer refused at the zenith
    (``BeamAngularDomainError`` is gone from this path). A fixed-mount squint is
    unchanged; the tier-6 squint characterization pins did not move.
  - **The Nasmyth elevation term is kept, its sign verified.** A cabin dipole
    ray-traced back through a flat tertiary on the elevation axis and the two
    dish mirrors has body angle ``const + el`` when the tertiary sends the beam
    to the right of an observer behind the dish (``alt-az+nasmyth-r``) and
    ``const - el`` to the left (spread 8.9e-16 rad over 1600 random cases per
    side; 1.76 rad with the opposite sign), the sign the receptor frame
    already uses. Squint and the receptor frame read it from one table.
  - **Equatorial mounts get a polar-axis body frame**: tilt in declination,
    then turn about the polar axis. It was the alt-az frame before. Body North
    is celestial North at the boresight (to 3.9e-15 in 600 random cases), so
    the receptor rule that never rotates an equatorial antenna is consistent
    with it, and the alt-az and polar-axis frames at one boresight differ by
    ``psi + pi`` (to 1.8e-15 rad in 600 random cases). The new module
    ``radiosim.core.beam.body_frame`` is the one definition the beam, pointing
    offsets, squint, the ``ludwig3`` receptor frame and the full-efield tangent
    rotation all use. On the fixture an equatorial and an alt-az squinting dish
    at azimuth 90 deg, tilt 10 deg differ by 1.24 (it was 0.75).
  - **Pointing offsets state their form**: ``form: azimuth_tilt`` (every
    mount; on an equatorial mount the boresight is converted) or
    ``form: hour_angle_declination`` (``hour_angle_offset_deg``,
    ``declination_offset_deg``; equatorial mounts only, otherwise
    ``PointingFormMountError``). The form is required, and the form and body
    frame enter ``assignment_fingerprint``.
  - **Linear-feed squint has its own convention literal.**
    ``cotton_uson_exact_v1`` is accepted only with ``r``/``l``; ``x``/``y``
    take ``differential_pointing_exact_v1`` (the X and Y beams pointed apart:
    Stokes I into Q in the feeds' own frame, so into Q and U on the sky for
    rotated feeds, and no V), a project modelling choice that no checked
    reference simulator models. A mismatch is ``beam.squint.convention_feed``.
  - ``BeamSystem.evaluate_jones`` loses ``boresight_parallactic_rad`` and
    ``boresight_altitude_rad``; ``ResolvedBeamAssignment`` gains
    ``mount_type``, recorded only for an antenna with a pointing offset (the
    one case where the body frame depends on it; a squint record carries its
    own mount); an antenna with a pointing offset or squint whose mount has no
    body frame is ``UnsupportedBeamMountError`` at beam assignment.
  - **Which fingerprints move.** A run with neither a pointing offset nor
    squint keeps its beam-state snapshot and ``scientific_sha256``: the
    snapshot's sha256 equals the parent's for the default two-antenna fixture
    and for the m-mode families ``mmode_point_stokes_i`` and
    ``mmode_point_full_stokes``, and the five shipped-config tier-6
    fingerprint pins pass unchanged.  A run with a pointing offset changes
    ``assignment_fingerprint`` and ``scientific_sha256`` (the payload now names
    the ``form`` and ``body_frame``), and so does a run with squint (its
    ``direction_convention`` literal becomes
    ``body_feed_ray_plus_half_pi_north_through_east_v2``, and a linear record's
    ``convention`` becomes ``differential_pointing_exact_v1``); no
    characterization pin records either fingerprint (the tier-6 squint pins
    record the cube, which is unchanged).

- **Breaking:** output refusals that came after the solver, or came as a
  raw ``OSError``, now come before the run and name their cause (queue rows
  115 and 142).

  - **Feed metadata before the run.** ``Simulator.check_result_format`` (which
    ``simulate`` and config mode call) now applies the two feed-metadata
    refusals of the Measurement Set and UVFITS writers (the first is now a
    warning; queue row 143, above): a
    UVFITS export of an antenna written ``fixed`` (``receptors.frame``
    ``ludwig3``, a full-efield beam, or a fixed mount with no frame named), and
    a ``ludwig3`` boresight moved by ``beams.pointing`` (Measurement Set and
    UVFITS). Before, ``check_result_format`` accepted each and ``save``
    refused it once the solver had run: 3 of 3 cases measured (``ludwig3`` on
    a fixed mount to UVFITS, a fixed mount with no frame to UVFITS, ``ludwig3``
    with a 5 degree elevation offset to a Measurement Set). For these two
    formats ``check_result_format`` now also resolves the beam assignments (no
    beam file is opened), so a beam section that does not resolve is refused
    there rather than at setup; a ``ludwig3`` alt-az or Nasmyth dish with no
    ``parked_feed_angle_deg`` is refused there with setup's own message and
    remedy. New public helper
    ``radiosim.io.standard_visibility.export_feed_failures``.
    ``radiosim validate`` applies the same rules to an instrument it
    resolves, and reads no data, so for a dataset layout (``uvfits`` or
    ``measurement_set``, the one layout that carries mounts) whose document
    saves a Measurement Set or UVFITS it now lists them under "Not checked"
    as "export feed metadata ...: the instrument source is read at setup",
    beside the UVFITS antenna limits it already listed there; they did not
    run, and the run applies them before the solver. Measured on 8 documents
    (``ludwig3`` with a 5 degree elevation offset, saved to a Measurement Set
    and to UVFITS): ``radiosim``, ``casa_loc`` and ``mwa_metafits`` layouts
    give unspecified mounts, which neither rule refuses, and ``validate`` and
    the run both accept (6 of 6); the offline pyuvdata ``known_telescope``
    entry HERA gives ``fixed`` mounts, and ``validate`` and the run both
    refuse, the run with 0 solver entries (2 of 2).
  - **Output paths the file system cannot take.** A directory on the way
    without search permission was refused with ``[Errno 13] Permission
    denied`` and a name over the file system's limit with ``[Errno 63] File
    name too long`` (4 of 4 cases measured with ``simulate``, all before the
    solver); both are now an ``OutputPathError`` naming the directory, or the
    name with its length in characters and in UTF-8 bytes. Whether a name is
    too long is asked of the file system (a lookup of the name in the nearest
    existing directory, which creates nothing), not counted here: APFS counts
    UTF-16 code units, measured as 255 ``a``, ``é`` or ``測`` and 127 emoji.
    The writers first create a temporary sibling whose name is the final name
    plus 38 characters (41 for a Measurement Set or a staged run directory),
    so a final name that fit but left no room for it failed after the solver
    with "could not create exclusive temporary file" (HDF5 names of 218 and
    233 ASCII characters measured on APFS); such a name is now refused before
    the run, naming the longest name of that form that fits. Measured on APFS:
    HDF5 names of 214 ASCII characters or 214 ``測`` plus ``.h5`` write, 215
    are refused; a Measurement Set name of 211 plus ``.ms`` writes, 212 is
    refused. ``Simulator.save`` called directly applies the same check before
    writing. In config mode the same two causes came as "Configuration setup
    failed: [Errno 13]" or "[Errno 63]" (an ``output_dir`` under a directory
    without search permission, an ``output_dir`` name of 300 characters); they
    are now a path issue ``output_path_unusable`` on ``workflow.output_dir``.
    The run directory is staged beside itself under its name plus 41
    characters, and the result file is written inside that staging directory
    through its own temporary sibling: a ``run_subdir`` of 215 or 220
    characters, or a ``result_filename`` of 215, 230 or 260 characters, failed
    after the solver and is now refused before it (214 writes for each, ASCII).
    The ``suffix`` collision policy's ``-NNN`` name is checked the same way.
    ``_path_status`` in ``radiosim.cli.workflow`` now raises
    ``OutputPathError``, not ``UnsafeOutputDirectoryError``, when ``lstat``
    fails for a reason other than a missing path.
  - **Documented, unchanged.** A Measurement Set with antenna numbers 0 and
    255 holds 256 ``ANTENNA`` rows, 254 of them with an empty name: the format
    identifies an antenna by its row, and pyuvdata pads the unused numbers
    with zero-position rows, which its reader drops (CASA 6.7.6
    ``msmetadata`` reports 256 antennas, with data on the baselines of 0 and
    255 only). See ``configuration.rst``. ``flux_min`` and ``flux_max`` of
    ``test_sources`` are now in the YAML example of ``sky_models.rst``, with
    their unit (``sky_model.flux_unit``); that example's
    ``reference_frequency_hz: 150.0e6``, which PyYAML reads as text, is now
    ``150.0e+6``.
  - The NUL-in-a-name and UVFITS HISTORY parts of row 115 were already on
    ``main`` (``03a3fce``): a NUL is refused at instrument resolution and the
    HISTORY escapes characters outside printable ASCII.

- **Breaking:** skyh5 files have one Stokes U convention and Rayleigh-Jeans
  kelvin on every route, every file records its conventions, and two new
  inputs read thermodynamic and K_CMB files (owner decisions D04 and D11;
  queue rows 85 and 86). See :doc:`migration_guide`.

  - **U is IAU North through East** in the file frame's (North, East) basis on
    every export route. The native polarization route wrote ``-U``: on a
    two-channel NSIDE-2 map with ``U = 0.5 I``, the native file stored
    ``U/I = -0.500`` and the plain HEALPix file ``+0.500``; both now store
    ``+0.500``. The native profile ``pyradiosky_1_1_0_theta_phi_v1`` (signs
    ``[1, 1, -1, 1]``) is renamed ``pyradiosky_1_1_0_file_ne_iau_v2`` (signs
    ``[1, 1, 1, 1]``) and the file schema becomes ``radiosim-native-skyh5-v2``;
    native materialization and transfer IDs change. A file written with the
    retired profile is refused by ``load_skyh5``, ``pyradiosky_file`` and
    ``skyh5_multifile`` with ``RetiredNativeProfileError``.
  - **A physical oracle test** reads a native file through pyradiosky's own
    ``coherency_calc``: at one NSIDE-8 pixel seen from HERA at azimuth 0.72
    deg and altitude 64.1 deg it equals the coherency of a pyradiosky model
    built directly from the IAU Stokes literal (to 1e-15 K), and its
    off-diagonal real part is 0.2473 K against ``U/2 = 0.25`` K; the retired
    file gave about ``-U/2``. pyradiosky rotates the ICRS basis there by
    0.503 deg, measured: the 0.622 deg parallactic angle at the 0.32 deg
    hour angle the test's transit search leaves (it compares apparent
    sidereal time with the ICRS right ascension) less the 0.123 deg position
    angle of the pole of date (0.500 deg summed).
  - **All three readers honour the native record.** ``pyradiosky_file`` and
    ``skyh5_multifile`` read a native file's U negated, without its tangent
    frame and with the channels re-sorted. They now verify the record, attach
    the canonical tangent frame and identity, and (``pyradiosky_file`` without
    ``frequencies``) keep the saved channel order; without loader options the
    result equals ``load_skyh5``'s, identity included.
  - **Every skyh5 file records its conventions** in the root attribute
    ``radiosim_skyh5_conventions`` (schema ``radiosim.skyh5-conventions.v1``):
    the U convention, the pyradiosky version the reading was validated against
    (``1.1.0``) and the writer's, that stored kelvin are Rayleigh-Jeans, and the
    model's Stokes-I label. The three readers refuse a record they do not read
    exactly.
  - **A skyh5 file's kelvin are always read as Rayleigh-Jeans.**
    ``brightness_conversion: planck`` on ``pyradiosky_file`` and
    ``skyh5_multifile`` was replaced by ``rayleigh-jeans`` for every map with
    only an INFO log (a skyh5 file always stores four Stokes rows); it now holds
    Stokes I as the Planck temperature of the same intensity and requires
    ``T > 0``. Q, U and V stay Rayleigh-Jeans. Measured on 144 Stokes-I values
    from 0.020 K to 492 K at 50 MHz, 150 MHz and 1.4 GHz, against the Planck
    law inverted in 50-digit arithmetic: at most 2 ulp apart.
  - **Planck maps are saved as Rayleigh-Jeans kelvin.** ``save_skyh5`` wrote a
    ``planck`` map's numbers unchanged: at 20 mK and 150 MHz the file held 0.02
    K where the Rayleigh-Jeans temperature of that intensity is 0.0166160 K, so
    pyradiosky read 1.2037 times the intensity. It now writes the
    Rayleigh-Jeans temperature of the same intensity (1 ulp from that value)
    and records the label; ``load_skyh5`` converts back and restores
    ``planck`` (96 values from 0.020 K to 59.4 K at 100 and 150 MHz came back
    within 1 ulp). A ``load_skyh5`` keyword that contradicts the recorded label is
    refused. A Planck-held map with the native identity (``pyradiosky_file``
    on a native file under ``planck``) is saved the same way through the native
    route, with the identity bound afresh to the Rayleigh-Jeans words, and
    ``load_skyh5`` returns it as ``planck`` with an identity of the Planck
    words: measured on 96 values, Stokes I came back within 2 ulp and Q, U and
    V bit for bit. The identity therefore changes on a Planck round trip.
  - **Every native loader result can be saved again.** A native file read by
    ``pyradiosky_file`` with an option (``frequencies``, ``single`` precision,
    ``planck``) or by ``skyh5_multifile`` now carries the native identity, and
    ``save_skyh5`` of it raised: ``sorted child requires explicit pixel IDs``
    for ``frequencies``, ``single`` and ``skyh5_multifile``, and ``sorted child
    requires rayleigh-jeans`` whenever ``planck`` was requested (alone or with
    the others). The parent loaded these without an identity and saved them
    through the plain route. The identity is now bound to explicit pixel IDs
    (``0 .. npix-1`` for a full-sky map, as ``load_skyh5`` returns), and the
    native writer widens a float32 map to float64 (exact) and binds the identity
    afresh; in the three cases measured, ``load_skyh5`` of the saved file
    returns the loaded values bit for bit. A native map wider than float64 is
    refused on save rather than narrowed (not reachable on osx-arm64, where
    ``longdouble`` is float64).
  - **Exactly-zero Q/U/V rows are dropped on load**, Q and U together and V on
    its own, so an I-only map no longer carries three zero cubes (4x memory).
  - **New** ``file_temperature_law`` (``rayleigh_jeans`` when not written,
    ``thermodynamic``, ``k_cmb``) **and** ``cmb_temperature_k`` on both
    loaders and their YAML sources. ``thermodynamic`` reads Stokes I as Planck
    temperatures; ``k_cmb`` multiplies all four Stokes parameters by
    ``x^2 e^x / (e^x - 1)^2``, ``x = h nu / (k T_0)``, with ``T_0`` required
    and never assumed. Both are refused on a file RadioSim wrote, a ``Jy/sr``
    file and a point file. On 192 values (48 pixels, four Stokes parameters)
    at 150 MHz with ``T_0 = 2.7255`` K the ``k_cmb`` result is at most 1 ulp
    from the 50-digit product, and the factor agrees with astropy's
    ``thermodynamic_temperature`` equivalency to a relative 1e-15.

- **Breaking:** ``fits_image`` loads by a stated route, frame and
  polarization reference, and its HEALPix route refuses images too fine for
  the grid (owner decisions D12 and D21, review item 3; queue rows 87 and 88,
  major findings 16 and 17, medium finding 47).

  - **Two routes.** ``representation`` is required: ``healpix_map`` or
    ``point_sources``, one point source per nonzero image pixel at the exact
    ICRS position of its centre, with a per-channel flux table (brightness
    times the pixel's own solid angle). The loader registers both
    representations.
  - **Resampling.** ``healpix_map`` requires ``nside`` (no longer 128 by
    default) and ``resampling``: ``interpolate`` (reproject's bilinear sample
    at each HEALPix pixel centre, the old behaviour) or ``flux_conserving``
    (each image pixel's flux split over sub-pixels and deposited on the four
    HEALPix pixels around each with healpy's bilinear weights, the transpose
    of interpolation; giving each sub-pixel whole to the pixel containing it
    was measured at up to 4.6e-3 of the flux in long-baseline visibilities
    along HEALPix seams, not falling as the resolution grows). On a 1 Jy source in a 2 arcmin beam at NSIDE 128,
    ``interpolate`` gave 157.67 Jy on a pixel centre and 2e-53 Jy half a pixel
    away; ``flux_conserving`` and the point route give the image's flux to
    1e-11 relative at offsets 0, 1/4 and 1/2 pixel. The comment that claimed
    bilinear resampling conserved flux is gone.
  - **Resolution limit.** The HEALPix route refuses an image whose ``BMIN``
    (or pixel scale, without a beam) is below ``resolution_limit`` HEALPix
    pixel widths, under both methods; the error names the NSIDE that passes,
    its memory and the point route, and the limit is written to provenance.
    The starting values, 24 (``interpolate``) and 36 (``flux_conserving``),
    are the smallest measured ratios at which the largest visibility error,
    over baselines up to ``1 / BMIN``, of a Gaussian beam image with 48
    pixels per beam against the same image as point sources is at most
    6.7e-4 of the flux, a third below 1e-3, in every case measured: 198 cases
    for ``interpolate`` (6.66e-4, at a HEALPix pole) and 240 for
    ``flux_conserving`` (6.74e-4, at an equatorial base-pixel vertex), at
    both poles and near them, Galactic poles under ``output_frame:
    galactic``, polar-cap seams and vertices, the equator and random
    positions, NSIDE 128 to 2048. ``interpolate`` is set by the poles: an
    image covering one carries 4.8e-2 at ratio 3 and 8.5e-4 at 20, while
    images centred in the equatorial zone stayed within 2.1e-4 from ratio 3
    on. With 4 image pixels per beam the same error at the starting values is
    2.1e-2 and 1.1e-2, with 8 5.9e-3 and 3.2e-3 (a pole, an equatorial vertex
    and 8 random positions at NSIDE 256); the user guide has the table.
  - **Frames.** The WCS frame is read; ``output_frame`` (``icrs``,
    ``galactic``, ``native``) is required for any image that is not ICRS,
    and ``native`` is refused for frames other than ICRS and Galactic. Q/U are
    resampled in the image's basis and turned at each output pixel into the
    output frame's basis by the exact pushforward of frame North
    (``frame_north_position_angle``, now public in
    ``support/point_frames.py``). A Galactic image's angle was 76.35 degrees
    off at ``(l, b) = (60, 30)`` and now agrees with spherical trigonometry to
    1e-10 rad at every HEALPix pixel and source; an FK4 B1950 image was 3.1e-3
    rad off and agrees with a fourth-order finite difference of astropy's
    transform to 1e-10 rad. A polarized image in a frame without an exact
    basis rotation (tested with ITRS) is refused. The provenance note names
    the WCS frame (a Galactic image without ``RADESYS`` was noted as ICRS) and every
    statement.
  - **Polarization reference.** ``polarization_reference`` (``frame_north``
    or ``image_vertical``, the ``+y`` pixel axis) is required for an image
    with nonzero Q or U and refused otherwise. A declared
    ``north_through_west`` sense is applied by the loader before the
    rotation, and the declaration applied after loading is the canonical one
    (new hooks ``loader_tangent_options`` and
    ``post_load_tangent_polarization_frame`` on ``SkySourceConfig``).
  - **Units.** A ``Jy/beam`` image loads only with ``beam_convolved: true``,
    on both routes; the statement is refused for other units. ``Jy/pixel`` is
    divided by each pixel's own projected solid angle (a Simpson integral of
    the WCS area element, within 1.3e-11 relative of the closed forms on SIN
    and CAR test images); on a SIN image of a uniform 1 Jy/sr sky the old
    reference-pixel area gave 1.0638 Jy/sr at 20 degrees from the centre and
    1.1527 at 30.

- **Breaking:** Measurement Set and UVFITS exports write each antenna's
  simulated feed angles and a mount type that matches the simulated receptor
  frame, and linear exports state their label order (owner decision D07, queue
  row 96).

  - **Feed angles.** Each antenna's output-basis feed angles carry its
    ``feed_rotation_deg``: ``(pi/2 + r, r)`` for linear and ``(r, r)`` for
    circular feeds (MS ``RECEPTOR_ANGLE``, UVFITS ``POLAA``/``POLAB``). Before,
    every antenna was written ``(pi/2, 0)`` or ``(0, 0)`` whatever its rotation.
  - **Mount type.** The pyuvdata ``mount_type`` under whose convention the
    written angles describe the simulated receptors: ``celestial`` writes
    ``equatorial``, ``az_za`` ``alt-az`` (Nasmyth mounts their own label),
    ``ludwig3`` ``fixed`` (a dish parked at the zenith adds its parked feed
    angle and, for Nasmyth, plus or minus 90 degrees), an ``equatorial`` mount
    and a full-efield beam keep ``equatorial`` and ``fixed``, a run with no
    frame named keeps the instrument's mount, and an unspecified mount is
    written ``other`` (unknown optics; pyuvdata stores feed angles only with a
    mount). Before, every antenna was written ``fixed``. For one Stokes-Q point
    source 20 degrees from the zenith with feed rotation 10 degrees, the
    simulated X-feed position angle agrees with the written angle under the
    written convention (Astropy geometry) within 2.97e-9 rad in twelve
    frame-and-mount cases, and is at least 0.137 rad off under every other
    convention; the old ``fixed`` ``(pi/2, 0)`` missed by up to 1.22 rad.
  - **Refused.** (The UVFITS half is now a warning; queue row 143, above.)
    UVFITS refuses an antenna written ``fixed``: CASA 6.7.6
    ``importuvfits`` reads pyuvdata's ``MNTSTA`` 7 as ``ALT-AZ+BWG-L``. Both
    formats refuse ``ludwig3`` with a pointing offset that moves the boresight.
  - **Label order.** ``export_feed_label_order`` (``x_east`` or ``x_north``)
    is required with no default for MS and UVFITS exports of linear feeds and
    refused otherwise (``workflow.export_feed_label_order``,
    ``--export-feed-label-order``, and the argument of
    ``Simulator.check_result_format``, ``Simulator.save``,
    ``write_measurement_set``, ``write_uvfits`` and
    ``project_simulation_result``). ``x_north`` stores RadioSim's ``YY`` as the
    file's ``XX`` and ``YX`` as ``XY`` and swaps the feed angles; HISTORY and
    the projection record name the order, and both readers require it for
    linear files and undo ``x_north``. ``StandardVisibilityData`` gains
    ``export_feed_label_order``.
  - An instrument read from a pyuvdata file takes mount ``other`` as
    unspecified. The scientific fingerprint does not change.

  See :ref:`feed angles and mounts <export-feed-metadata>` and the migration
  guide.

- **Breaking:** the m-mode truncation gate refuses a run whose horizon-free
  harmonic sum has not converged in ``l``, in every case measured (owner
  decision R6-1, review findings N1 and R3-1; queue row 103, rounds 3 and 4). The gate predicate is now
  ``sci004_two_tier_direct.v4``. Its new tier 1c compares the horizon-free
  cube on the ``qcheck`` quadrature, at ``lmax`` and at the reserved
  ``lcheck``, with the exact horizon-free direct sum over the same directions
  and exposures (128-node Gauss-Legendre per exposure, the 64-node difference
  added as its own bound). The run passes when the residual at ``lmax`` is
  at most ``1e-8`` of the largest horizon-free direct visibility ``V``, or
  when it is at most ``1e-3 * V`` and falls from ``lmax`` to ``lcheck`` by at
  least ``max((lcheck / lmax)**6, 5)``; otherwise it raises
  ``MModeTruncationGateFailed``, whose message names ``lmax``, the residual,
  both limits, the tail factor and how tier 1c decided, and advises a larger
  ``lmax`` or ``rime`` when the residual falls fast and ``ludwig3``, a
  full-efield beam or ``rime`` when it falls slowly. The gate record
  (``result.solver.direct_gate``) gains
  ``horizon_free_direct_cube_sha256``, ``truncation_lmax``,
  ``truncation_lcheck``, ``horizon_free_direct_quadrature_jy``,
  ``horizon_free_truncation_jy``, ``horizon_free_truncation_check_jy``,
  ``horizon_free_truncation_limit_jy``, ``horizon_free_tail_factor`` and
  ``horizon_free_tail_factor_floor``, ``horizon_free_tail_residual_limit_jy``
  and ``horizon_free_direct_max_jy``.
  Every m-mode ``scientific_sha256`` changes, through the solver's source
  bytes.

  - **What is refused.** A receptor basis singular inside the beam converges
    about as ``l**-2``: polarized ``celestial`` with the celestial pole above
    the horizon, and polarized ``az_za`` (the zenith). Measured in 36 cases on
    two fixtures (``lmax`` 16 to 48), the 16 refused cases had residuals of
    1.46e-3 to 0.181 Jy (1.1e-3 to 2.5e-2 of the largest visibility) and tail
    factors of at most 3.85; the first of them, polarized ``celestial`` at
    ``lmax = 16``, misses an independent direct sum by 1.77e-2 of the largest
    visibility, its residual 2.27e-2 Jy over 1.29 Jy. In the 236 such
    cases measured (16 on two fixtures with baselines of 3.4 to 4.0 m, and
    220 in a scan of baselines of 6 to 24 m, ``lmax`` 8 to 32, quadrature
    ``nside`` 8 and 16), none passed.
  - **The residual bound** (round 4, review finding R3-1). A tail factor
    alone bounds no residual: where the fringe and the beam are not resolved
    at ``lmax`` the smooth part falls fast whatever its size. With the
    factor alone a polarized ``celestial`` run (two antennas 19.8 m apart,
    ``lmax = 20``, quadrature ``nside`` 16) passed the whole gate with 43% of
    its largest visibility unconverged. In the 880-cell scan, the factor alone
    passed 36 singular-basis cells (residuals 4.1e-2 to 0.80 of the largest
    visibility) and smooth cells with residuals up to 0.96; with the bound all
    220 singular-basis cells are refused, the 173 passing cells carry at most
    9.9e-4, and 487 smooth cells not yet resolved at their ``lmax`` (residual
    1.2e-3 or more) are refused.
  - **Both limits are relative** (round 5, review finding R4-1). The residual
    bound was first floored at a largest visibility of 1 Jy, so the run above
    with every flux times 1e-3 (largest visibility 1.2 mJy) still passed with
    43% unconverged. Both tier-1c limits are now fractions of ``V`` with no
    absolute floor: the forward model is linear in flux and its rounding noise
    is relative (converged residuals 1.9e-14 to 1.6e-13 of ``V``), and a sky
    with no contribution has an exactly zero residual. A test checks that a
    sky scaled by 1e-3, 1 and 1e3 gets the same tier-1c decision in four
    cases, one for each way the tier decides. The scan was rerun with both skies' fluxes times 1e-3
    (largest visibilities 1.16 to 2.13 mJy) and with one source at Dec -88 deg
    (largest visibilities 0.39 to 0.6 Jy), 1320 cells: every faint cell gets the
    same decision, by the same clause, as its bright twin (880 compared), all
    330 singular-basis cells are refused (the floored bound had passed 23 of
    them, up to 0.79 unconverged), and no passing cell carries more than 9.9e-4
    of its largest visibility (the floored bound had passed 2.2e-3 on the Dec
    -88 deg sky).
  - **What passes.** ``ludwig3``, the short dipole, every unpolarized sky and
    the scalar characterization families: of the 20 passing cases, those whose
    residual was above the limit carried at most 2.9e-4 of the largest
    visibility and fell to ``lcheck`` by at least 11.9 (the
    ``ludwig3`` residual at ``lmax = 16``, 3e-4 to 4e-4 Jy, is the ablation's
    own window below the horizon and falls about 7000 times by 24). Against
    ``rime`` (public runs, ``lmax = 16``) the passing ``ludwig3``, short-dipole
    and unpolarized ``celestial`` runs differ by their disclosed deficits
    (0.12021, 0.16710 and 0.11579 Jy) to 4.1e-9, 1.4e-8 and 4.1e-8 Jy; the
    refused polarized ``celestial`` run would have differed by 0.12924 Jy, of
    which tier 1c attributes 0.0227 Jy to the unconverged horizon-free part.
    See :doc:`user_guide/configuration` for the full table.
  - **Characterization families.** ``mmode_point_full_stokes`` and
    ``mmode_circular_receptor`` now name ``receptors.frame: ludwig3``. Under
    ``celestial`` (their sources lie 15 deg from the pole) tier 1c refuses
    them: residual 0.167 and 0.181 Jy, tail factors 3.56 and 2.78 against
    11.4. Under ``ludwig3`` both pass: residual 5.09e-5 Jy, tail factors 493
    and 455, tier-1a shell 6.6e-9 and 7.1e-9 Jy against limits of 7.2e-8 and
    7.3e-8, convergence factors 5.41 and 5.16.
  - **Characterization pins moved** (``scientific_sha256``, osx-arm64-py311):
    ``mmode_single_scalar_mode`` ``15f0fa9d...`` to ``307c24d4...``,
    ``mmode_point_stokes_i`` ``0b91f414...`` to ``ce7a1339...``,
    ``mmode_point_full_stokes`` ``b2413b0a...`` to ``93899bad...``,
    ``mmode_circular_receptor`` ``d5cb1c37...`` to ``211373de...``, and the
    point-only run of ``test_mmode_point_shapes.py`` ``8b448309...`` to
    ``f15675a7...`` (round 3 recorded ``cac928d1...``, ``acc25eb8...``,
    ``5a286324...``, ``33134c4d...`` and ``87801519...``, and round 4
    ``e6bca812...``, ``8e8ea8ed...``, ``807bf5a5...``, ``37745784...`` and
    ``d96dda52...``; rounds 4 and 5 moved all five through the solver's source
    bytes alone: the four family cubes are bit-identical to round 3's, and both
    changes alter only the gate's decision, not the cube computation). The scalar families' cubes are bit-identical to before and
    their tier-1a and tier-2 statistics unchanged; their tier-1c residuals are
    1.03e-8 and 2.12e-8 Jy (tail factors 1.4e5 and 8.1e4). The digests moved
    through the solver's source bytes, and the polarized families' through
    their receptor frame as well.
  - **The spectrum refusal names every refused form.** The
    ``mmode_public_spectrum`` message now reads "sampled, log-polynomial and
    ordinary-polynomial spectra require rime"; the rule itself is unchanged,
    and ``radiosim validate`` lists the check the same way.
  - **Sources near or across the horizon are refused**, under full-efield
    and scalar beams alike (review finding O1). On the
    three-antenna fixture (``lmax = 16``, quadrature ``nside`` 8, one
    unpolarized 1.1 Jy source at RA 120 deg, latitude -30.7 deg), the short
    dipole: a source that crosses the horizon (Dec -30 and +20 deg) is refused
    by the **frame certificate**, on its cube term (``cube_max`` 0.626 and
    0.697 Jy against a 5.0e-5 Jy limit; every horizon count and the root and
    mismatch measures pass). That term adds, for each exposure piece that
    contains a horizon crossing, an error disk scaled by the beam's certified
    peak, not by its value at the horizon. A source that comes within a degree
    of the horizon without crossing (Dec -60 deg, lowest altitude 0.7 deg)
    passes the certificate and is refused by the **truncation gate's tier 2**
    (convergence factor 1.37 against 2.0; the horizon Gibbs error does not
    converge). Dec -64 deg passes both (factor 5.30). This is not particular
    to full-efield beams: the same sources under the scalar aperture beam fail
    the same checks (``cube_max`` 0.630 Jy at Dec -30; factor 1.19 at -60).
    Use circumpolar sources or ``rime``. The BeamFITS full-efield beam was not
    measured.

- **Breaking:** the ``mmode`` solver gains the receptor frames, full 2x2 beams,
  Gaussian sources and the ICRS-to-CIRS transport of Q and U, both solvers
  transport Q and U by the physical rotation of the basis, and every result
  declares its Stokes convention (owner decisions D01, D02, D06, D13, D14, R2
  and R5-1; queue rows 103 stage A, 113 and 95). Every m-mode
  ``scientific_sha256`` changes: the m-mode solver modules hash their own
  source bytes into the frame certificate, and the input identity now records
  the receptor frame, mount and full-efield flag of every antenna.

  - **Receptor frames.** ``receptors.frame`` (``celestial``, ``az_za``,
    ``ludwig3``) acts under ``mmode`` as under ``rime``, through the ``rime``
    solver's own frame term. The m-mode kernel states the coherency in the
    frozen ``CIRS(t0)`` North/East pair of each direction; a receptor fixed to
    the ground is carried into it by the angle between the frozen CIRS pole
    and the site's geodetic pole. ``mmode_receptor_frame`` is gone.
  - **The frame is required under** ``mmode`` **too** where it can change the
    result (a sky with Stokes Q or U, or antennas the frame would not rotate
    alike): an omitted frame is rejected after the sky loads with
    ``ReceptorFrameRequiredError``, where ``mmode`` used to read it as
    ``celestial``. The characterization families ``mmode_point_full_stokes``
    and ``mmode_circular_receptor`` now name ``frame: celestial``.
  - **Full-efield beams.** The analytic ``short_dipole`` and BeamFITS beams
    under ``uvbeam_peak_common_v1`` run under ``mmode``
    (``mmode_short_dipole`` is gone; ``mmode_public_beam`` now refuses
    ``beams.squint`` only). The certificate bounds such a beam by its largest
    operator norm on the native grid (the short dipole by 1).
  - **Aperture physics.** Support legs and Zernike surfaces run under ``mmode``
    (``mmode_aperture_physics`` is gone).
  - **Gaussian sources.** A source with a major axis above zero is the
    ``rime`` solver's elliptical Gaussian written on the sphere through the
    orthographic coordinates of its ICRS tangent plane (flux element
    ``S G(l, m) dl dm``, polarization parallel-transported from the centre),
    integrated as a Gauss-Hermite cloud whose order per axis bounds the
    relative error of ``exp(i k x)`` by ``2**-60``. ``mmode_point_morphology``
    is gone; a malformed shape is still refused, and a Gaussian too extended
    for its tangent plane is refused by name (``mmode_gaussian_extent``).
  - **Q/U transport (D13).** Catalogue Q and U are rotated from each source's
    ICRS basis into the frozen ``CIRS(t0)`` basis before the spin expansion,
    with the image of ICRS North under the exact derivative of Astropy's
    ICRS-to-CIRS map (``icrs_to_cirs_tangent_angle``, sharing the derivative
    code with the ``rime`` solver's transport). The ledger, the certificate's
    direct oracle and the input identity read the transported values.
  - **Q/U transport angle, both solvers (R2).** The angle is now the physical
    rotation of the catalogue basis -- the rotation part of the polar
    decomposition of the tangent map, from the images of both North and East
    (``tangent_rotation_angle``) -- instead of the image of North alone, under
    ``rime`` (``tangent_basis_angle``, point and HEALPix paths) and ``mmode``
    alike, so the two solvers agree. Light deflection shears the map, so the
    two differ: 6.7e-9 rad median over 20,000 random directions (6.8e-9 rad
    for the ICRS-to-CIRS map), 9.9e-9 rad at 90 deg from the Sun, 1.3e-6 rad at
    10 deg, 1.3e-4 rad at 1 deg and 5.3e-4 rad at 0.5 deg (36 directions per
    ring, 2025-01-01 and 2025-06-01). Six ``rime`` production characterization
    cubes move on osx-arm64 (py311 and py312, each reproduced in two fresh
    processes), by 2.7e-10 to 4.9e-10 of their peak: ``healpix_polarized``
    ``6a40c8c4...`` to ``5b0f8699...`` (py311) and ``fef7a21a...`` to
    ``f28922c3...`` (py312); ``heterogeneous_receptor_bases`` ``404945a3...``
    to ``a60a6ca9...``; ``point_gaussian_morphology`` ``f37580e2...`` to
    ``a8bde5b8...``; ``point_polarized_2times`` ``ff856759...`` to
    ``b6155735...``; ``point_squint_rotated_linear_receptor`` ``408f66cc...``
    to ``69e31e62...``; the full-efield sky-frame cube ``a1f81492...`` to
    ``c645c316...`` (the same digest in both Python cells where it was before).
    Other platform cells still need a measurement.
  - **Stokes convention of a result (D06).** ``SimulationResult`` and
    ``LoadedSimulationResult`` declare ``pol_convention == "sum"``
    (``I = XX + YY``), the value the HDF5 file and the ``UVData`` projection
    declare; it enters neither fingerprint.
  - **Fixed polarization.** Rows marked ``fixed_polarization_mask`` (a BBS file
    read with ``polarization_spectrum: fixed``) keep Q, U and V in Jy under
    ``mmode`` too (``mmode_fixed_polarization`` is gone).
  - **Point spectra (stage B, D29 addenda 3 to 5).** The m-mode solver
    evaluates every point spectrum with the evaluator the ``rime`` solver uses
    (``evaluate_point_flux_at_freq``) at each channel: piecewise power laws,
    validity bounds, polarization tables declared ``intrinsic`` or
    ``rotated``, and a rotation measure, which is no longer refused.
    ``mmode_piecewise_spectrum`` and ``mmode_polarization_table`` are gone;
    ``mmode_public_spectrum`` refuses only sampled, log-polynomial and
    ordinary-polynomial spectra. A channel past a validity bound or outside a
    table raises ``ValueError``, as under ``rime``. Measured on three sources
    (one piecewise with two breaks, bounds and RM 2 rad/m², its 60 MHz
    reference on a break; one with an intrinsic table and RM 1.5; one with a
    rotated table and RM 4), four channels (50, 60, 75 and 90 MHz) and the
    short dipole: the m-mode per-channel Stokes equal ``rime``'s per-channel
    tables bit for bit; power-law rows keep the earlier m-mode arithmetic bit
    for bit (64 random rows with fixed-in-Jy rows and a zero RM); the
    horizon-free cube against an independent direct sum from the closed-form
    Stokes agrees to 1.1e-13 to 1.5e-13 per channel at ``lmax = 32`` (at 24
    the 75 and 90 MHz channels miss by 2.0e-12 and 9.4e-11 for every source
    alike, harmonic truncation of the longer baselines in wavelengths). The
    public run (``lmax = 16``, quadrature ``nside`` 8) passes the gate
    (horizon-free shell 1.2e-9 Jy against a 2.1e-8 Jy limit, factor 6.82, 222
    s) and differs from ``rime`` by 0.190343 Jy, its truncation deficit
    0.190343 Jy plus 4.0e-7 Jy (largest visibility 2.08 Jy).
  - **Spin pairing (harmonic convention v2).** The linear field
    ``Q_H + i U_H`` is expanded in spin ``-2`` harmonics and its conjugate in
    spin ``+2``; ``execution.mmode.harmonic_convention`` is now
    ``radiosim.shaw-polarized-harmonics.v2`` and ``v1`` is rejected with
    guidance naming ``v2``. This was a defect of the earlier releases: under the
    old pairing a smooth polarization field converged as ``1/l``: the
    projection of one fixed vector onto the sky, exactly degree 2 in the
    spin ``-2`` harmonics (coefficients at most 2.3e-15 above ``l = 2``), had
    coefficients 1.3e-2 at ``l = 40`` in the spin ``+2`` ones, and the
    short-dipole kernel's spin-2 transfer fell to 6.5e-15 by ``l = 24`` with
    the new pairing against 1.9e-2 at ``l = 40`` with the old (quadrature
    ``nside`` 32). Against an independent direct sum (horizon-free,
    ``lmax = 24``) the polarized short dipole missed by 1.3e-2 with the old
    pairing and agrees to 2.6e-13 with the new; the unpolarized one agrees to
    3.7e-14 either way. Point-source results converge to the same limit under
    both pairings, the old one slowly. The spin labels are the package's own:
    its ``spin_ylm(s)`` is the Goldberg et al. (1967) harmonic of spin ``-s``
    (agreement 7.3e-16 for ``l = 2`` to 6), so the package's spin ``-2`` is
    spin ``+2`` in Goldberg's and the usual CMB labelling, where ``Q + i U``
    has spin ``+2``; the physics is the same.
  - **Horizon-free tier for** ``ludwig3``. The truncation gate's horizon-free
    shell samples a beam at ``abs(alt)``; for a ``ludwig3`` antenna it now also
    multiplies the response by ``1 - (1 - u)**8``, exactly 1 on the visible sky
    and zero at the antipode of the boresight, where Ludwig's frame is
    singular.
  - **A polarized** ``celestial`` **run with a scalar beam converges slowly**,
    whichever pairing, and the gate does not see it: the kernel has constant
    components in a basis singular at the celestial pole, which at this
    fixture's site is 30.7 deg above the horizon, inside the beam, and the
    gate's horizon-free tier compares two quadratures of the same sum. Its
    horizon-free harmonic cube against an independent direct sum (quadrature
    ``nside`` 16; ``nside`` 32 gives the same to 1e-14) misses by 1.8e-2 of
    the largest visibility at ``lmax = 16``, 4.6e-3 at 24, 5.7e-3 at 32,
    1.1e-3 at 48 and 1.4e-3 at 64, against 3.7e-14 unpolarized and 2.6e-13
    for the polarized short dipole at 24; the independent review measured
    5.7e-2, 1.7e-2, 1.2e-2 and 5.5e-3 at 16, 24, 32 and 48 on its own fixture.
    The two re-pinned polarized characterization families were of this kind.
    The truncation gate now refuses such a run (tier 1c, the entry above), and
    the two families name ``ludwig3``.

  Measured on a three-antenna fixture (baselines 4.0, 3.4 and 3.9 m, 2.5 m
  dishes, 50 MHz, latitude -30.7 deg, two circumpolar sources at declinations
  -75 and -62 deg, 49 sidereal samples):

  - **Against an independent direct sum, horizon-free** (``lmax = 24``,
    quadrature ``nside`` 16; frames from 3D vectors, the transport angle from
    Astropy central differences, Gaussians from a polar quadrature with
    Rodrigues transport; largest difference relative to the largest
    visibility): 2.6e-13 for the polarized short dipole, 3.7e-14 unpolarized,
    3.8e-14 for two Gaussians (FWHM 2 x 1 and 1.5 x 0.67 deg) in Stokes I,
    4.4e-14 for them polarized on the dipole, and 3.8e-14 for an aperture with
    two support legs, a coma and a defocus mode, and 4.3e-13 for rows with
    ``fixed_polarization_mask`` on two channels (spectral index -0.8; scaling
    their Q, U and V with Stokes I instead misses by 2.1e-2); the solver's own
    kernel along
    the sources' paths matches it to 2.8e-13 to 2.9e-13 for ``celestial``,
    ``az_za`` and ``ludwig3``. Against this sum, the Gaussians as points miss
    by 1.4e-3 and 1.3e-3, the run without the transport by 1.8e-3 and with the
    transport's sign reversed by 3.6e-3.
  - **Public runs** (``lmax = mmax = 16``, quadrature ``nside`` 8; largest
    visibility 0.82 to 1.58 Jy): ``celestial``, ``ludwig3``, the short dipole,
    the Gaussians in Stokes I, the Gaussians polarized under ``ludwig3``, the
    aperture and the fixed-polarization rows (horizon-free shell 8.4e-11 Jy,
    factor 4.04, rime gap equal to its 0.1474 Jy deficit to 1.4e-6 Jy) pass the
    gate (horizon-free shell 5.5e-13, 1.22e-8, 7.8e-13,
    2.5e-13, 1.19e-8 and 3.3e-13 Jy against limits of 1.0e-8 to 1.6e-8 Jy;
    convergence factors 3.34, 3.35, 3.03, 2.88, 3.34 and 3.04). ``az_za`` is
    refused by it (horizon-free shell 4.0e-3 Jy against 1.4e-8), its frame
    being singular at the zenith, the beam's peak. Against ``rime`` at the same
    exposure-averaged UTC grid the m-mode cubes differ by 0.08 to 0.17 Jy,
    which equal the gate's own truncation deficits at this ``lmax``; an
    independent direct sum with the horizon, through the frozen frame, differs
    from each m-mode cube by that deficit (to 4e-13 Jy for the ``celestial``,
    ``ludwig3`` and dipole point skies; to 9e-8 Jy for the Gaussians, whose
    outer quadrature points set during some exposures, which that sum's fixed
    16-node time rule does not split) and from ``rime`` by 9.5e-6 Jy for those
    point skies (6.0e-6 to 7.4e-6 relative, the frozen-frame floor) and by
    4.8e-4 and 5.5e-4 Jy for the
    Gaussians (4.1e-4 and 3.9e-4 relative), ``rime``'s flat envelope ignoring
    the beam's and the ``w`` term's variation across 2-degree sources. A
    Gaussian run costs more: 1039 s against about 200 s for the same sources
    as points, every quadrature point being a direction of the certificate.
  - **Characterization pins moved** (``scientific_sha256``, osx-arm64-py311):
    ``mmode_single_scalar_mode`` ``3bb674a9...`` to ``15f0fa9d...``,
    ``mmode_point_stokes_i`` ``aa1fb642...`` to ``0b91f414...``,
    ``mmode_point_full_stokes`` ``e10c8bb8...`` to ``b2413b0a...``,
    ``mmode_circular_receptor`` ``1e68c61d...`` to ``d5cb1c37...``; and the
    point-only run of ``test_mmode_point_shapes.py`` ``ae648cc8...`` to
    ``8b448309...``. The two scalar families' cubes and gate statistics are
    unchanged (the Stokes-I family cube is bit-identical); the two polarized
    families' cubes move by 1.3e-2 and 1.4e-2 of their largest visibility.
    Stage B moved none of these cubes (each is bit-identical to stage A's);
    the digests moved through the solver's source bytes alone.

- **Breaking:** the receptor frame of a scalar beam is one array-wide setting,
  ``receptors.frame``: ``celestial``, ``az_za`` or ``ludwig3``, with no default
  (owner decisions D01 and D02; queue row 100, rime side). It is the
  solver-owned ``P`` slot of the chain, ``P_p(s) = R(beta_p(s))``, applied to
  every antenna whose receptors have no orientation of their own (a scalar or
  squinted beam on a ``fixed``, unspecified, ``alt-az`` or Nasmyth mount); it
  never rotates an ``equatorial`` antenna or a full-efield beam.
  ``celestial`` is ``beta = 0`` (the former fixed-mount behaviour); ``az_za``
  is the per-direction parallactic angle plus the Nasmyth term (the former
  ``jones.P``; pyuvsim's, matvis's, WODEN's and OSKAR's frame); ``ludwig3`` is
  ``psi_b(s) + pi - A_b(s) + gamma + nasmyth el_b``, Ludwig's third
  definition about the antenna's beam-frame boresight, regular at the zenith.

  - ``jones.P`` is removed and rejected at schema validation with a hint
    naming ``receptors.frame``; rule R15 is gone. On the two-antenna test
    fixture with three random polarized sources, ``az_za`` on an ``alt-az``
    mount reproduces the parent's ``alt-az`` plus ``jones.P`` cube bit for bit,
    and ``celestial`` on an unspecified mount the parent's fixed-mount cube.
  - The frame is required where it can change the result: a sky with Stokes
    Q or U, or antennas that would not all be rotated alike. Such a ``rime``
    run that omits it is rejected after the sky loads
    (``ReceptorFrameRequiredError``); the ``mmode`` side is in the entry
    above.
  - ``parked_feed_angle_deg`` (default block or override) is required under
    ``ludwig3`` for every ``alt-az`` or Nasmyth antenna whose boresight is
    exactly the zenith, and rejected wherever it is not read
    (``ParkedFeedAngleError``). An override that sets only
    ``parked_feed_angle_deg`` counts as content, so the empty-override message
    now reads "must set at least one of 'basis', 'feed_rotation_deg' or
    'parked_feed_angle_deg'" (it named only the first two).
  - ``az_za`` rejects a direction exactly at the zenith (altitude
    ``pi/2`` in binary64; ``ReceptorFrameDomainError``). On the parent,
    ``jones.P`` gave that direction ``0`` at azimuth 0 and ``-pi/2`` at
    azimuths 37, 90 and 180 deg, from the signs of floating-point zeros.
  - Measured on the parent (latitude -30.72152 deg): a fixed-mount receptor's
    ``X`` axis is 5.89 deg from the Ludwig-3 axis at zenith angle 10 deg,
    azimuth 90 deg (Q-to-U leakage -0.204), 22.79 deg at zenith angle 45 deg,
    azimuth 90 deg, and 57.83 deg at zenith angle 60 deg, azimuth 135 deg;
    ``alt-az`` plus ``jones.P`` is 90 deg from it at azimuth 90 deg (Q to -Q).
  - The frame and every parked feed angle enter ``receptor_sha256`` (and so
    ``scientific_sha256``) only when set; a run that sets neither keeps its
    fingerprint. A former ``jones.P`` run's ``jones_sha256`` changes because
    the ``P`` block left its Jones record.
  - Verification: ``ludwig3`` matches a vector Ludwig-3 co-polar axis to
    1.4e-14 rad (3,000 random directions per pointing offset, five offsets
    including the exact zenith), the parked angle to 1.4e-15 rad (2,000 directions), and
    ``az_za`` the vector vertical-circle axis to 1.2e-15 rad (2,000 random
    directions per mount). The pyuvsim 1.4.0 comparisons pass unchanged with
    ``az_za`` in place of ``jones.P``.

- **Added:** ``beams.model.kind: short_dipole``, a built-in analytic
  full-efield crossed short-dipole pair fixed to the ground (owner decision
  D01 item 4): each dipole answers the projection of its axis onto the sky,
  so the feeds are unequal and non-orthogonal off the principal planes. It
  goes through the full-efield composition
  ``E = C^dagger Rot(chi) J_native R(psi(s))`` with the dipoles turned to the
  receptor feed rotation. Linear receptors and a ``fixed`` or unspecified
  mount only; ``squint``, ``surface_error`` and ``aperture_physics`` are
  refused; ``mmode`` runs it too (entry above). The name was used by
  a removed scalar beam type (see the migration guide). Verification: the
  native field equals pyuvdata 3.2.1's ``ShortDipoleBeam`` to within 7.5e-16
  (500 random directions), and ``C E`` equals the dipole axes dotted into
  celestial North and East to within 3.7e-15 (400 random directions, three
  feed rotations, three pointing offsets). Against pyuvsim 1.4.0 running
  ``ShortDipoleBeam`` (3 sources, 3 times, 3 channels, 3 baselines) a Stokes I
  and V sky agrees to 2.9e-14 relative; for Q and U pyuvsim 1.4.0 with
  pyradiosky 1.1.0 mirrors the polarization angle of a full-efield sky, and
  RadioSim's Q and U responses reproduce pyuvsim's for a reflected input of
  the same ``|Q + iU|`` to 7.8e-13 relative.

- **UVFITS exports for CASA, MWA metafits without TILEDATA, and the UVFITS
  primary-header budget (queue row 126, owner decision R5-4).**

  - A UVFITS export that states ``uvfits_precision`` (required for a
    ``complex128`` result since the export choices were added) now records the
    choice by name: the HISTORY line ``uvfits_precision=float32`` or
    ``uvfits_precision=float64`` and the projection-record field
    ``uvfits_precision``. RadioSim's reader refuses a record whose stated
    precision is not the stored visibility dtype. A file that states no
    precision (a single-precision result) records none and keeps its bytes.
    Measured with CASA 6.7.6 ``importuvfits`` on 8 RadioSim files (6
    antennas, telescope names MeerKAT and VLA, numbered from 1 or written
    with ``add_one``): the 4 ``float32`` files imported (42 rows each, with
    ``antnamescheme`` ``old`` and ``new``) and the 4 ``float64`` files were
    refused ("handles only FLOAT, SHORT, LONG and BYTE data").
  - CASA names imported UVFITS antennas by number, and the file cannot change
    that, so it is documented rather than changed. casacore's
    ``MSFitsInput::fillAntennaTable`` writes ``NAME`` from ``NOSTA`` (the
    number, or ``VA01``/``EA01``/``CA1`` for VLA, EVLA and CARMA under
    ``antnamescheme='new'``) and ``ANNAME`` to ``STATION``. In the 8 imports
    measured, ``NAME`` held ``1`` to ``6`` (``VA01`` to ``VA06`` for VLA under
    ``new``) and ``STATION`` the file's names.
  - ``mwa_metafits``: a file with no ``TILEDATA`` extension is read from HDU 1
    when, and only when, HDU 1 is a binary table without an ``EXTNAME``, the
    extension pyuvdata's MWA reader, WODEN and PyFHD read by position. Each
    antenna's source record then names ``HDU 1 (no EXTNAME)``. Any other file
    without ``TILEDATA`` is refused, and the message says what HDU 1 is. In
    the 6 WODEN copies of metafits 1088285600 measured (all refused before),
    each of the three numberings gives the same 128 tiles (number, name and
    position) as PyFHD's copy, which names ``TILEDATA``.
  - The UVFITS reader scans at most 262,144 bytes of the primary header (3,276
    card images). The writer now counts every card image pyuvdata 3.2 writes,
    HISTORY and the rest, with Astropy's own card splitting, at each stage of
    the existing HISTORY shortening, before the file is written. The count
    equalled the written files' raw card count in all 10 files measured (two
    precisions; antenna numbers below and above 255; telescope names of 1,
    12, 69 and 300 characters). On a 3-antenna result, 3,081 one-character
    history lines exported before and 3,082 were refused after the file was
    written; now the full record is kept to 3,079 lines, the stubs from 3,080,
    the collapsed history from 3,149, and 20,000 lines export. A telescope
    name too long for any header is refused before the run; for a 3-antenna
    ``float32`` export, names up to 104,855 characters export, 104,856 to
    106,530 are refused after the run but before any file is written (the
    HISTORY record holds snapshots of the run), and from 106,531 before the
    run.
  - ``antenna_layout_examples/example_casa_loc.cfg``, which the README names,
    loads (10 antennas). The loader, not the example, was wrong, and it was
    corrected with the UVFITS export choices: CASA's own reader
    (``casatasks/private/simutil.py``, ``readantenna``) strips ``#`` and blanks
    around ``key=value`` and reads the frame as ``coordsys.upper()[0:3]``.

- **Breaking:** point-source spectra (owner decisions D24 and D29 addenda 3
  to 5; queue rows 83 and 101).

  *A sampled spectrum without Q/U or V.* A ``PointSpectrum`` that has no Q and
  U (or no V) on a source whose reference Q/U (or V) is nonzero now needs
  ``polarization_from_reference``, with no default; a payload without it is
  refused by name. Its one value ``"fractional"`` keeps the reference
  polarized fraction against the table's Stokes I at the channel within 1 Hz
  of the reference frequency and applies the rotation measure. Before, such
  Q, U and V were held fixed in Jy and the rotation measure was ignored: for a
  table of 4, 2, 1 Jy at 100, 150, 200 MHz with reference Q, U, V = 0.2, 0.1,
  0.05 Jy at 150 MHz and RM = 5 rad/m², the polarized fraction went 5.6 %,
  11.2 %, 22.4 % across the three channels; it is now 11.18 % at all three,
  with Q and U rotated by RM (lambda² - lambda_ref²). The fixed-in-Jy reading
  is removed, not offered as a value.
  ``PointSpectrum.from_polarization_fractions`` builds explicit Q/U/V tables
  from fractions, a rotation measure and a stated reference wavelength. A nonzero rotation measure on a source
  whose table Q or U is nonzero is refused (table values are as observed).
  The solver, HEALPix materialization and combination, and the catalogue cut
  apply the same rule, and the raw evaluators
  refuse a sampled table with a nonzero reference value it lacks instead of
  using that value in Jy. ``to_pyradiosky`` and ``save_skyh5`` now write the
  explicit tables: the same source exported as ``[I, 0, 0, 0]`` before
  (FINDINGS-medium #61) and now carries Q, U, V with the 11.18 % fraction.

  *A piecewise power-law spectrum* for any point source:
  ``PointSourceData.piecewise`` (``PointPiecewiseSpectrum``) holds ordered
  break frequencies, one index per segment and optional lower and upper
  validity bounds. The flux is continuous at every break, a reference
  frequency may lie on a break, and a frequency outside a bound raises. Q, U
  and V follow the same scaling by default, and the rotation measure is
  applied after it. Against ``mpmath`` at 50 digits, the scale
  ``S(nu)/S_ref`` was within 2.67 eps (float64 relative) in 3,374 measured
  cases (random breaks, indices from -3 to 2, frequencies 10 MHz to 2 GHz and
  on the breaks); across 1,012 breaks one ulp of frequency either side moved
  it by at most 3.75 eps; inside the reference segment it is the single power
  law expression, bit-identical in the three frequencies tested.

  *An independent polarization table*: ``PointSourceData.polarization_table``
  (``PointPolarizationTable``) gives Q, U, V per source as rows of frequency,
  Q, U, V, interpolated linearly; a frequency outside the table raises. Its
  declaration is required: ``"intrinsic"`` (rotated by RM lambda²) or
  ``"rotated"`` (passed through whatever the rotation measure). The rime
  solver evaluates both forms once per run on the simulated channels: for a
  two-source sky (one piecewise with bounds and RM, one with an intrinsic
  table), 3 baselines, 2 times and 4 channels, its visibilities matched those
  of the closed-form Stokes values written as a sampled spectrum within
  3.51 eps of the largest visibility (1.8e-15 Jy of 2.29 Jy).

  ``save_skyh5`` writes such a payload in full (HDF5 group
  ``radiosim_point_spectrum``, schema ``radiosim.point-spectrum.v1``,
  documented in the sky-model guide) and ``load_skyh5`` restores breaks,
  indices, bounds, the table with its declaration and the rotation measure
  bit for bit; ``to_pyradiosky`` and ``write_bbs`` refuse it.
  The observability planner evaluates the piecewise form too.
  ``execution.simulator: mmode`` evaluates both forms with the same
  evaluator (see the m-mode entry). ``SkySolveRequest`` and
  ``Simulator.source_arrays`` carry the two blocks as copies whose arrays are
  read-only snapshots, like every other column. ``SpectralType`` gains
  ``PIECEWISE_POWER_LAW``, and ``SourceArrays`` gains the keys ``piecewise``
  and ``polarization_table``.

- **Breaking:** Measurement Set and UVFITS exports require
  ``export_pol_convention``, ``sum`` or ``avg``, with no default
  (``workflow.export_pol_convention``, ``--export-pol-convention``, and the
  ``export_pol_convention`` argument of ``Simulator.check_result_format``,
  ``Simulator.save``, ``write_measurement_set`` and ``write_uvfits``). A missing
  choice is refused by name before the run; the choice is refused for HDF5 and
  summary JSON.

  - ``sum`` stores the visibilities as computed (``I = XX + YY``, the values
    every file held before).
  - ``avg`` stores every correlation multiplied by exactly 2
    (``I = (XX + YY) / 2``).

  The file declares the choice through pyuvdata's ``pol_convention`` (UVFITS
  ``POLCONV``, Measurement Set ``pyuvdata_polconv``), a HISTORY line and the
  projection record; before, no file declared a convention. RadioSim's readers
  require the flag, refuse a file whose flag is missing, unrecognised or
  different from its record (every MS and UVFITS file written before this
  change has none), and divide an ``avg`` file by 2. The in-memory result, HDF5,
  summary JSON and the ``UVData`` object of ``project_simulation_result`` stay
  ``sum``; that object declares ``pol_convention="sum"``, and the writers scale
  only the file. The choice is not part of ``scientific_sha256``.

  Measured on one 2 Jy source (Q = 0.6, U = 0.4, V = -0.2 Jy) on the phase
  centre, three antennas, two times and two channels:

  - **Stored values.** In every cell, the ``avg`` file held exactly twice the
    ``sum`` file (pyuvdata read-back of the Measurement Set and of the
    ``float32`` and ``float64`` UVFITS files). At the first time, both files
    matched the closed-form Stokes products within 1e-8 Jy. The ``sum`` files'
    data were byte-identical to the parent commit's files of the same run.
  - **Read-back.** RadioSim's readers returned byte-identical arrays for the two
    choices.
  - **CASA 6.7.6.** CASA's own Stokes I (the ``ms`` tool, polarization ``I``)
    was 0.5 of the source's I from ``sum`` and 1.0 from ``avg``. This held for
    the Measurement Set and for the ``float32`` UVFITS file after
    ``importuvfits``. CASA did not follow the keyword (0.5 with
    ``pyuvdata_polconv`` set to ``sum``), and ``importuvfits`` did not carry
    ``POLCONV`` into its Measurement Set.

  Native HDF5 declares the ``sum`` convention too. Schema ``5.0.0`` adds the
  required root attribute ``pol_convention = "sum"``. The reader refuses a
  ``5.0.0`` file without it, or with another value, by name, and rejects
  schema ``4.0.0`` files with ``UnsupportedSchemaVersionError`` (re-run the
  simulation; there is no upgrade path). The same run gave the same
  ``scientific_sha256`` and ``provenance_sha256`` before and after the change.
  The in-memory ``SimulationResult`` declares it too (``pol_convention``; see
  the m-mode entry above). The
  Measurement Set and UVFITS readers name a missing or unknown flag value
  themselves; pyuvdata's reader refused such values only with a general
  error.

  See :ref:`the export convention <export-pol-convention>` and the migration
  guide.
- NVSS ``size_upper_limits: half`` and ``limit`` load a row whose axes are
  both upper limits as a circle, instead of refusing the load: its diameter is
  half (``half``) or all (``limit``) of the row's minor-axis limit (``MinAxis``)
  and its position angle, which NVSS leaves blank on such rows, is not needed.
  This is the owner's answer to the open question of fix 57 (2026-12-03).
  ``zero`` still loads such a row as a point; a row with one axis a limit
  keeps its handling, and a blank position angle on any other row with unequal
  axes still refuses the load. The load report counts the rows loaded this
  way, and counts a circle of a 0 arcsec minor-axis limit as a point. Live on
  CfA (2026-12-03), the 2 deg cone at (150, +2): 572 of 668 rows have both
  axes flagged, every one with a blank position angle, and minor limits of
  14.2 to 104.0 arcsec (median 41.0); both rules load all 668 rows, the 572
  as circles, each axis equal to the served value under the ``double`` and
  ``single`` presets.

- **Breaking:** ``realistic_foreground_sky`` refuses before any load or
  download five inputs it refused only after one. It now holds a catalogue
  floor sent in ``bright_catalog_kwargs`` to the confusion band, a check it
  did not make before. A layer loaded in its own ``region`` now reports that
  region's coverage (queue row 120). Measured
  with every socket connection and name lookup of the process recorded and
  stopped, GLEAM at the stated host, the default ``haslam`` template: on the
  parent each case below, except where it says otherwise, opened a socket
  (the network probe ahead of the diffuse map) before it was refused; now
  each is refused with no socket and no diffuse load (20 cases). Every
  "now" in this entry passes ``diffuse_kwargs={"output_frame": "icrs"}``,
  which the diffuse loaders now require (next entry); the parent took no
  frame.

  * A ``bright_catalog_flux_min_jy`` that is not a finite number (NaN,
    ``inf``, and ``-inf`` beside a fully subtracted template), and a
    ``flux_limit`` in ``bright_catalog_kwargs`` that is not a finite number.
    The VizieR loader refused these after the map; a string raised
    ``TypeError`` there. A ``flux_min`` that is not a finite number is
    refused too, before the catalogue is loaded. On the parent,
    ``test_sources`` (10 sources, ``flux_max=20``, seed 11, at 200 MHz,
    beside ``haslam``) behaved in two ways:

    - With ``distribution="random"`` it raised numpy's ``OverflowError`` in
      its own load for NaN and ``inf``, with no socket.
    - With its default distribution it refused NaN in the disjointness check
      after its own load, and built a sky for ``flux_min=inf``.
  * An unknown GLEAM ``catalog``, MALS or LoTSS ``release`` or RACS ``band``,
    with the loader's own message. The loaders and the recipe now share the
    check (``gleam_catalog_key`` and ``release_catalog_key`` in
    ``loaders/vizier/point_catalogs.py``, ``racs_band`` in
    ``loaders/vizier/racs.py``).
  * A ``provenance`` in ``diffuse_kwargs`` whose ``monopole_convention`` the
    combination's monopole rule refuses: ``mean_subtracted`` beside the
    catalogue's ``absolute_no_cmb`` (under every ``mixed_model_policy``) and
    ``unknown`` (under ``error``). On the parent the map and the catalogue
    were requested first; with the catalogue answered with no row (GLEAM and
    NVSS in a 10 deg cone) the combination still refused, so the early
    refusal stops no build the parent made.
  * A ``flux_limit`` in ``bright_catalog_kwargs`` below the diffuse
    subtraction threshold, for a catalogue that needs the network, under the
    default ``mixed_model_policy="error"``: the diffuse rules of the chain
    are now checked at the floor sent as well as at
    ``bright_catalog_flux_min_jy``. On the parent, GLEAM at 3.0 Jy in a
    10 deg cone beside ``haslam`` (2 Jy at 408 MHz, 3.294 Jy scaled to
    200 MHz) was downloaded and then refused by the combination. Under
    ``warn`` or ``allow`` the combination warns or passes, and for a local
    catalogue such as ``test_sources`` it applies its own rule after the
    catalogue load. In those cases this check is not made.

  New check: a floor sent in ``bright_catalog_kwargs`` (``flux_limit`` or
  ``flux_min``) is now held to the confusion band, for any catalogue. The
  combination never compares the catalogue with the confusion layer, and the
  parent checked the band only against ``bright_catalog_flux_min_jy``, so it
  built skies with a gap or a double count. Two failures are caught:

  * a band that stops below the floor sent, leaving a gap;
  * a band that reaches above the floor sent, counting the sources between
    in both layers.

  Under ``error`` the recipe now refuses before any load; under ``warn`` it
  builds and emits one ``UserWarning`` that names the gap or the overlap;
  under ``allow`` it builds silently. At ``bright_catalog_flux_min_jy``
  itself the band still raises under every policy.

  Sample: a fully subtracted template (``source_subtraction=all``), floor
  3.5 Jy, band (0.5, 3.5) Jy with ``intema2017_tgss_150mhz``, a 10 deg cone,
  NSIDE 16. The catalogues were ``tgss`` at 150 MHz (stubbed, no row) and
  ``test_sources`` (10 sources at 150 MHz):

  * ``flux_limit=5`` for ``tgss``, or ``flux_min=5`` for ``test_sources``,
    leaves a 3.5–5 Jy gap.
  * A floor of 3 counts 3–3.5 Jy twice.

  On the parent each of these 12 calls built a sky with no warning (2
  catalogues × 2 floors × 3 policies). Now:

  * Under ``error`` all 4 are refused with no diffuse load and no catalogue
    load.
  * Under ``warn`` all 4 build, each with one warning.
  * Under ``allow`` all 4 build with none.

  Floor 3.5 builds unchanged under every policy.

  ``max_rows=0`` was already refused before any request on the parent of this
  change (``4db3426``).

  A ``region`` in ``bright_catalog_kwargs`` or ``diffuse_kwargs`` replaces the
  recipe's ``region`` for that layer, and that layer's coverage is now cut to
  the region it was loaded in, not to the recipe's. ``test_sources`` (400
  sources requested, 4 loaded) in the cone of radius 10 deg at (180, -30)
  under a recipe ``region`` cone of radius 10 deg at (60, -30), NSIDE 32: on
  the parent the bright layer claimed a footprint of 0 pixels while its 4
  sources lay in its own cone, and the result claimed coverage 0.007593 (the
  recipe cone alone); now the bright layer's footprint is its cone's 5,977
  pixels at the footprint NSIDE 256, every source inside it, and the result
  claims 0.015193, the union of the two cones. A catalogue loader that takes
  no ``region`` now keeps the coverage its load declares (whole-sky for a
  whole-sky load) instead of claiming the recipe's region. Every one of the
  21 registered loaders takes ``region``, so this applies only to a loader
  registered by the user.

  A region that holds every pixel of the coverage grid now gives ``FULL_SKY``
  coverage (fraction 1.0, no footprint) from ``SkyModel.filter_region``,
  ``coverage_provenance`` (new ``footprint_coverage``) and the recipe;
  ``filter_region`` also sets ``monopole_k`` to ``None``, as for any region
  (the recipe's combined sky recomputes its own). Before, ``SkyProvenance`` raised a
  ``ValidationError`` for the ``PARTIAL_SKY`` they set beside a footprint of
  every pixel; ``SkyRegion.coordinate_range(0, 360, -90, 90)`` and a circle of
  radius 180 deg reached it through ``test_sources``, ``poisson_confusion``
  and ``filter_region``. The recipe with ``test_sources`` and ``haslam`` at
  NSIDE 16 over either region now gives maps equal, element for element, to
  the build without a region.
- **Breaking:** the diffuse loaders take a required ``output_frame``
  (``icrs`` or ``galactic``, no default): ``load_diffuse_sky`` and
  ``load_pysm3``, ``kind: diffuse_sky`` and ``kind: pysm3``, the diffuse
  aliases' ``options`` (``gsm2008``, ``haslam``, ...), the
  ``realistic_foreground`` recipe's ``diffuse_kwargs``, and ``radiosim
  simulate --sky-model gsm`` (``--output-frame``). A source without it is
  rejected when the document is validated; the Python loaders raise
  ``TypeError``. ``galactic`` keeps pygdsm's and PySM3's Galactic pixels and
  only averages them down (``healpy.ud_grade``). ``icrs`` rotates the map at
  ``working_nside`` and then averages it down; earlier releases averaged the
  native map down to the target NSIDE first and rotated it there.
  ``working_nside`` (new, optional) defaults to the model's native NSIDE
  (pygdsm's map; for PySM3 the largest ``max_nside`` of the components in
  PySM3's ``presets.cfg``). On pygdsm's 150 MHz maps, the rms of
  ``(map - reference) / reference``, with the reference the native map's
  area average over each ICRS output pixel (64 x 64 samples per pixel), went
  from 1.7e-2 to 1.8e-4 (Haslam, NSIDE 64), 2.2e-2 to 2.1e-4 (GSM2008, 64),
  5.0e-3 to 2.7e-4 (LFSM, 64) and 1.7e-1 to 6.3e-4 (GSM2016, 64); the
  reference's own sampling error at those NSIDEs is 4.5e-5 to 2.9e-4 rms
  (64 against 32 samples per side). ``docs/user_guide/sky_models.rst``
  ("Output frame") lists NSIDE 32 to 512. Every diffuse map and every
  visibility computed from one changes; no characterization pin loads a
  diffuse model.
- The Galactic-to-ICRS rotation is astropy's (true ICRS), replacing healpy's
  ``coord=["G", "C"]`` matrix, whose equatorial frame is FK5 (J2000), 1.5356e-7
  rad (31.67 mas, astropy's FK5-to-ICRS frame bias) from ICRS.
- PySM3's polarized and unpolarized loads give the same Stokes I. The
  polarized path rotated I by spherical harmonics and the unpolarized one by
  pixels; on PySM3 ``s1`` at 150 MHz and NSIDE 64 the two differed by
  3.6e-2 rms relative (0.69 at most). Both now rotate I by pixel. Q/U are
  rotated by spin-2 harmonics with healpy's pixel weights (``map2alm``,
  ``rotate_alm``, ``alm2map`` at ``lmax = 3 * NSIDE - 1``): on the exact
  l = 2 spin-2 field of a constant tensor the rotated Q/U match the field in
  ICRS to 4.1e-13 of its peak at NSIDE 32 to 128. Fields with structure up
  to l = 5 (20 random tensor fields times ``(a.n)**3``) come back with a
  largest error of, in median, 1.2e-3 of the peak at NSIDE 32 (2.4e-3 at
  worst), 5.4e-4 at 64 (2.2e-3) and 2.3e-4 at 128 (6.9e-4), largest near the
  poles. healpy
  publishes no pixel-weight file below NSIDE 32 and there proceeds without
  weights (with a logged warning): the l = 2 field then rotates to 3.9e-3 of
  its peak at NSIDE 16.
- ``convert_healpix_frame(model, "icrs" | "galactic", working_nside=None)``
  converts a loaded full-sky HEALPix map between the two frames (pixel
  rotation for I and V, spin-2 harmonic rotation for Q/U, Planck Stokes I in
  intensity), so a Galactic map can be combined with ICRS components. The
  rotation primitives ``rotate_scalar_map``, ``rotate_linear_polarization``,
  ``galactic_to_icrs_matrix`` and ``frame_rotation_matrix`` are exported from
  ``radiosim.core.sky``.
- A document whose sources fix HEALPix maps in two frames (a Galactic diffuse
  source with an ICRS one, a ``fits_image`` or a ``healpix_map`` test
  source) is rejected at validation instead of failing in
  ``prepare_sky_model`` after loading; ``radiosim validate`` reports
  polarized point sources binned into a polarized Galactic PySM3 map under
  ``healpix_map`` as ``healpix_frame_polarized_binning``.

- **Breaking:** ``jones.T.mapping_function`` (``niell`` or ``simple``) is
  required, with no default; a ``T`` block without it is rejected at schema
  validation at ``jones.T.mapping_function``. Earlier releases used ``niell``
  silently. A document that writes ``mapping_function: niell`` gives the same
  cube, ``T`` snapshot, ``jones_sha256`` and ``scientific_sha256`` as the same
  document without it on the parent commit (one run of the test fixture with
  a Saastamoinen zenith delay and an opacity), because the snapshot already
  recorded the default value.
- **Breaking:** ``jones.Kd`` and ``jones.X`` require ``reference_frequency_hz``
  (finite, non-negative, no default), as CASA's ``K`` and ``KCROSS`` solutions
  are referenced to a frequency. ``Kd`` becomes
  :math:`\mathrm{diag}(e^{-2\pi i(\nu-\nu_\mathrm{ref})\tau_{p0}},
  e^{-2\pi i(\nu-\nu_\mathrm{ref})\tau_{p1}})` and ``X``
  :math:`\mathrm{diag}(1, e^{i(\phi_x+2\pi(\nu-\nu_\mathrm{ref})\tau_x)})`,
  so ``phase_rad`` is the in-band phase at the reference. A block without the
  field is rejected at schema validation at
  ``jones.Kd.reference_frequency_hz`` or ``jones.X.reference_frequency_hz``,
  for ``X`` also when no delay is set. ``0`` reproduces the earlier
  zero-frequency form: three runs (``Kd``; ``X`` with a common phase and
  delay; ``X`` with a phase and delay per antenna) gave cubes bit-identical to
  the parent's. The field is recorded in the term snapshot, so ``jones_sha256``
  and ``scientific_sha256`` of every run with ``Kd`` or ``X`` change.
  ``jones.value_convention: pyuvdata`` negates ``phase_rad`` only, not
  ``delay_s`` or the reference. Measured with CASA 6.7.6 on RadioSim's
  Measurement Sets (4 alt-az antennas with ``P``, 4 polarized point sources, 3
  times 300 s apart, 4 channels at 100–130 MHz, cross-correlations; largest
  absolute difference between ``applycal``-corrected and uncorrupted data,
  relative to the largest uncorrupted amplitude), with the reference set to
  the caltables' 120 MHz: a ``K`` table holding ``-delay_s`` reproduces ``Kd``
  to 9.8e-8 with no other table (1.35 with ``+delay_s``; 1.94 for the same
  table against a run referenced to 0); ``Kcross`` ``-delay_s`` with ``Xf``
  :math:`e^{-i\phi_x}` reproduces a common ``X`` to 1.7e-7 (0.090 with
  ``+delay_s``; 0.27 against a run referenced to 0); a per-antenna ``X`` with
  delays needs a ``B`` table for the per-antenna scalar and reaches 2.0e-7.

- **Breaking:** the ``bbs`` loader asks which reading a file means where DP3
  and OSKAR read it differently, and reads it as both do where they agree
  (owner decisions D23 1-7, review item 6, R1 item 11; queue rows 82, 133,
  114). ``load_bbs`` and ``kind: bbs`` gain three options, each with no
  default, required only when the file has what it concerns, refused when it
  has none, and recorded in the new ``SkyProvenance.reader_conventions`` as
  ``(source, name, value)``:

  * ``plain_angle_unit`` (``rad`` or ``deg``) for an ``Ra`` or ``Dec`` written
    as a bare number in a file with a format line or in DP3's default layout.
    Such a value was read as degrees. OSKAR reads it as radians; what DP3 reads
    was not checked. The bare-number refusal in DP3's default layout is gone.
    OSKAR's numeric layout stays in degrees.
  * ``empty_field_convention`` (``dp3`` or ``oskar``) for an empty or missing
    Stokes I, and a ``GAUSSIAN`` row's empty or missing axis or orientation,
    which were refused. ``dp3``: 1 Jy, 1 arcsec, 1 deg. ``oskar``: 0, and a
    format without a Stokes I column or a row that ends before its Stokes I
    field is refused, as OSKAR refuses them.
  * ``polarization_spectrum`` (``fixed`` or ``follows_stokes_i``) for Q, U and
    V of a row with a spectral slope and no ``RotationMeasure`` field: DP3 keeps
    them fixed in Jy, OSKAR scales them with Stokes I, as RadioSim did. Such a
    row that loaded before needs it now. ``PointSourceData`` gains
    ``fixed_polarization_mask`` for the DP3 reading; the ``rime`` solver
    evaluates it on the NumPy, JAX and Dask backends, ``mmode`` evaluates it
    too (entry above), and HEALPix materialization and
    combination, catalog-guided bright-source subtraction and ``to_pyradiosky``
    refuse it by name. ``write_bbs`` writes a fixed row with an empty
    ``RotationMeasure`` where the file has that column, and refuses a model
    whose rows need both readings in a file without one.

  ``LogarithmicSI`` is read by its first character, in either case, as DP3
  (``strToBool``) and OSKAR read it: ``t``, ``y`` or ``1`` is true and ``f``,
  ``n`` or ``0`` false, so ``tru``, ``fals``, ``nope`` and ``10`` are read
  where the whole-word rule refused them. Both readers trim the field, remove
  one pair of quotes but not the blanks inside them, and read an empty field
  as the format default, else true. They differ on a first character that is
  neither, a blank inside quotes (``' t'``) included: DP3 refuses it and OSKAR
  reads it as true; RadioSim refuses it, as DP3 does (``' t'`` was read as
  true before).

  An empty or missing ``SpectralIndex`` is flat on every row; a logarithmic
  row with a reference frequency used to get the power law -0.7. This also
  makes a logarithmic Q/U row without spectral terms give back the Q and U it
  states at its ``ReferenceWavelength`` (0.091 Jy off before for Q = 0.3,
  U = 0.4, RM = 5, ``ReferenceWavelength`` = 1.5 m).

  The position columns DP3 and OSKAR define are read: ``RaD``/``DecD`` in
  degrees, OSKAR's ``ra_deg``/``dec_deg``, and DP3's ``RaH``, ``RaM``,
  ``RaS``, ``DecH``, ``DecM``, ``DecS``, combined as DP3's ``string2pos`` does.
  A format that gives a coordinate twice or not at all is refused at its
  format line, as OSKAR refuses it (and DP3, except ``RaD`` with ``ra_deg``, a
  name DP3 does not read); a missing ``Ra`` column used to put
  every source at Ra = 0.

  Rows read as DP3 and OSKAR read them, or as OSKAR reads a form only OSKAR
  reads: quoted values are read without their quotes,
  and a separator inside quotes does not split (``'1.5'`` was refused,
  ``'GAUSSIAN'`` with no axes escaped the empty-shape refusal and loaded as a
  point, ``"a,b"`` split the row); an empty column
  name takes a field (it shifted every later field); ``Name=value`` without
  quotes is a default, as OSKAR reads it (the column was read as one named
  ``I=1.5``); a format line separated by blanks, and its rows, are read
  (``# (Ra Dec I)=format`` was a comment, so the file was read in degrees in
  OSKAR's numeric layout; its bare numbers now need ``plain_angle_unit``); a
  numeric row of 11 numbers is OSKAR's older row without a rotation measure
  (its axes were read one column early and its position angle lost), one of
  10 numbers is refused (OSKAR skips that line and reads the rest of the
  file), and a numeric row ends at a field that starts with ``#``, as OSKAR
  reads it (such a row was refused); a numeric row of more than 12 fields is
  still read as its first 12, as OSKAR reads it, now with a warning; a
  position that is not finite is refused, as DP3 refuses it (it loaded as
  NaN, or a region dropped it without a message); ``load_bbs`` accepts a
  ``pathlib.Path``.

  Sample: 4,000 generated valid files (2,385 with a format line, 807 in DP3's
  default layout, 808 in OSKAR's numeric layout; one to five rows; positions
  in every form; Gaussian, polarized, rotation-measure, logarithmic and
  ordinary rows), each loaded at standard and fast precision before and after,
  with the old reading stated where the new loader asks
  (``plain_angle_unit='deg'`` in 483 files, ``polarization_spectrum=
  'follows_stokes_i'`` in 479). Metric: every stored array, name and model
  field. 2,943 files load bit-identically; the other 1,057 differ only on the
  1,368 logarithmic rows with an empty ``SpectralIndex`` and a reference
  frequency, where -0.7 became 0: in ``spectral_index`` (all 1,057 files) and
  in the first column of ``spectral_coeffs`` (883 of them, 1,140 rows: the
  files that store a coefficient table); no other array changes. Written
  back with ``write_bbs``, the 1,598 of the 2,943 that the writer takes give
  byte-identical files, and the other 1,345 are refused with the same message.

- UVFITS export accepts more than 255 antennas. It refused them before the run
  ("UVFITS requires 1 through 255 antennas"; reproduced with ``radiosim
  simulate`` at 256 and 300); such a run is now written. The rule's lower bound
  needs no replacement, because an instrument holds at least one antenna. Measured on 12 files written by ``radiosim
  simulate`` (256 and 300 antennas, 2 times, 2 channels; a layout numbered from
  0 under ``keep`` and under ``add_one``, and one numbered from 1; each at
  ``float32`` and ``float64``):

  - pyuvdata 3.2.1 stores the numbers in the ``ANTENNA1`` and ``ANTENNA2`` group
    parameters and, once a number reaches 255, writes no ``BASELINE``
    parameter, so the one-byte baseline code the old limit came from is not
    used. It read every file back with all 256 or 300 antennas and all 32,896
    or 45,150 baselines (autocorrelations included), and RadioSim's reader
    returned the run's own numbers (``add_one`` undone).
  - CASA 6.7.6 ``importuvfits`` imported every ``float32`` file numbered from 1
    (``add_one``, or the layout numbered from 1): 256 or 300 antennas, every
    row's antenna pair found in pyuvdata's reading of the same file, and each
    row's power summed over the four correlations equal to pyuvdata's. It
    failed on the ``keep`` files, which hold antenna number 0, with the error it
    gives on number 0 at 6 antennas ("access to non-existing row
    18446744073709551615 in column DISH_DIAMETER"), and refused the
    ``float64`` files (``BITPIX -64``), as for smaller arrays.
  - No crash was seen. pyuvdata's writer warns that numbers above 255 may
    crash ``importuvfits``; in these files ``importuvfits`` either imported or
    raised ``RuntimeError`` inside a process that then exited normally.
  - No new choice is needed. The one combination CASA failed on, a number 0
    kept as 0, already needs ``uvfits_antenna_numbers`` stated (see the UVFITS
    export choices entry under Changed), and ``UvfitsAntennaNumberWarning``
    still cautions about numbers above 254.

- **Breaking: every catalogue load states its conventions** (VizieR
  catalogues, RACS, and the ``realistic_foreground`` bright catalogue). None
  has a default: a load that leaves one out is refused before any request,
  naming the choices, and each value is written to ``provenance.notes`` with
  a report of the rows it decided. Migration: ``docs/migration_guide.md``,
  "Catalogue load conventions".

  * ``flux_limit`` (Jy) is required; the registry's ``default_flux_limit`` and
    the recipe's default ``bright_catalog_flux_min_jy`` are gone. The refusal
    names the cut column, its frequency and, where measured on CfA, the
    smallest positive value the catalogue lists (WENSS ``Speak`` 4 mJy/beam).
  * ``flux_quantity: integrated | peak``. The registry lists each catalogue's
    columns by quantity; a quantity a catalogue does not publish is refused
    (VLSSr peak only, NVSS and 3CR integrated only). GLEAM ``integrated`` loads
    ``Fintfit200`` (``Fintfit200-SP`` for GLEAM-X) and ``Fintwide`` where the
    fit is blank, counted in the notes; ``Fpwide`` is labelled Jy/beam. Live
    on CfA (2026-12-03), 8 GLEAM loads equalled an independent query.
  * RACS reads CASDA's ``AS110.`` tables: a required ``table`` picks sources
    or components, RACS-Low reads both parts (outside and inside
    \|b\| = 5 deg), and the flux column follows ``flux_quantity``. Live on
    CASDA (2026-12-03), 12 of 12 loads equalled an independent TAP query.
  * ``row_selection`` is required where a catalogue offers more than one
    (WENSS, VLASS, MALS); a load reports the rows and flux the selection
    removed (VLASS ``main_sample``, 1 deg cone at (150, +2): 11 of 103 rows,
    0.102456 Jy). VLASS ``load_duplicate_partners``, off unless written, loads
    the other copy of a duplicated component whose preferred copy is an empty
    island or fails the selection (same cone: 1 row, 0.012143 Jy). A fourth
    VLASS selection, ``main_with_sidelobes``, keeps every component without
    the sub-5-sigma ``QualFlag`` bit (2), so possible sidelobes stay, and
    drops empty islands (same cone: 97 rows against 92 for ``main_sample``).
  * ``source_sizes: intrinsic | none`` on TGSS, SUMSS, NVSS and VLASS. NVSS
    reads its ``l_MajAxis``/``l_MinAxis`` flags and states
    ``size_upper_limits`` (``zero``, ``half``, ``limit``); TGSS states
    ``resolved_test`` (``size_errors`` with ``resolved_error_multiple``, or
    Intema et al. 2017 Eq. 3 ``flux_ratio``) and loads the beam-deconvolved
    axes of resolved rows north of +19.1 deg. South of it, where the beam is
    larger and unknown, an unresolved row loads as a point and a load with a
    row that would be deconvolved is refused. A Gaussian row with unequal axes and a blank position angle is
    refused. Live, 1 deg cones: the parent loaded all 161 NVSS rows at (150,
    +2) as Gaussians, 133 of them from two upper limits with the blank angle
    read as 0 deg, and all 63 TGSS rows at (150, +40) at their beam-including
    size; now 28 (``zero``) and 34 (``flux_ratio``) are Gaussians, each equal
    to an independent computation within float32 rounding.
  * ``spectral_index: catalogue | fixed | screened``, with
    ``fixed_spectral_index`` or ``missing_spectral_index`` as stated numbers;
    the built-in GLEAM -0.8, MALS 0.0, other VizieR -0.7 and RACS 0 are gone.
    ``screened`` (MALS DR2) keeps ``SpIndex`` where every stated criterion on
    ``e_SpIndex``, ``FluxP / Islrms`` and ``DistPtg`` holds, else
    ``SpIndexfit`` where its fit did not fail and, when
    ``max_spectral_index_error`` is stated, its error ``e_SpIndexfit`` is
    within it too, else the missing index. The report counts rows per rule and
    indices outside -2.5 to +1.5 and, given the simulated frequencies, gives
    the total at the lowest one and its spread from the index errors. Live: a
    screened MALS DR2 load of the 0.5 deg cone at (169.79, -6.03), ``all``,
    ``integrated``, flux limit 0, S/N 50, 60 arcmin and error 0.2, kept 31 of
    327 ``SpIndex`` values, took none from ``SpIndexfit``, and gives 6.92402
    +/- 0.175 Jy at 150 MHz against 1.10559 Jy at 1.27 GHz.
  * MALS DR1: ``flagged_pointings: include | exclude`` for the 14 pointings
    Deka et al. 2024 flag (Table 5), optional ``max_pointing_noise_ujy``, and a
    repeat winner that skips a pointing more than ``winner_noise_ratio`` (3)
    times noisier than the group's quietest. For J223634.03-143321.7 in SPW2
    it loads 606.585 mJy where nearest-centre loaded 44.127 mJy (NVSS 541.9
    mJy at 1.4 GHz). MALS DR2 keeps nearest-centre unless a ratio is stated:
    the rule's copy was nearer NVSS in 9 of 25 measured groups.
    ``coverage_noise_ratio`` (DR1 3, DR2 5) is settable, and a DR2 load
    reports the flux beyond 66 arcmin of its pointing centre.
  * ``radiosim simulate --sky-model gleam`` is refused, naming these fields; a
    YAML document states them.

- **Breaking:** ``jones.value_convention`` (``casa_disk`` or ``pyuvdata``, no
  default) says which domain typed complex ``G``, ``B``, ``X``, ``D`` and ``M``
  values are written in. ``casa_disk`` is RadioSim's internal convention, the
  one CASA reads from the Measurement Set and UVFITS files RadioSim writes;
  values are used as typed, and every cube is unchanged. ``pyuvdata`` is the
  conjugate convention of a pyuvdata ``UVData`` object, UVH5 and hera_sim: every
  complex ``G``, ``B``, ``D`` and ``M`` value is conjugated and every ``X``
  ``phase_rad`` negated, once, before any matrix is built.

  * **When it is required.** A document is rejected at schema validation,
    naming the terms, when it has a non-zero ``G`` ``phase_error_rad``, a
    non-zero ``X`` ``phase_rad``, a non-zero ``ixr`` ``phase_rad`` in ``D``, or
    a ``B``, ``D`` or ``M`` value with a non-zero imaginary part, and sets no
    convention. A document with none of those is rejected if it sets one.
    Delays in seconds and every ``Rc``, ``Kd``, ``P``, ``T``, ``Z`` and ``Q``
    value are outside the field. Documents whose ``G``, ``B``, ``X``, ``D`` and
    ``M`` values are real need no change and keep their ``jones_sha256``.
  * **Record.** Each ``G``, ``B``, ``X``, ``D`` or ``M`` term snapshot whose
    block is complex records ``value_convention`` beside the values as typed,
    so it enters ``jones_sha256`` and ``scientific_sha256``; the summary's
    ``jones`` block reports it. A document that adds ``value_convention:
    casa_disk`` to its complex values gives the same cube as before, bit for
    bit, and a new ``scientific_sha256`` (nine variants of the W2-07 workload
    below: ``G``, ``B``, ``D``, ``X`` per antenna, ``X`` common, ``X`` with a
    delay, ``D`` with ``X``, ``G`` with ``D``, ``M``).
  * **Measured.** Workload: 4 alt-az antennas with ``P``, 4 polarized point
    sources, 3 times 300 s apart, 4 channels at 100–130 MHz,
    cross-correlations, ``standard`` preset; metric: the largest absolute
    difference relative to the largest reference amplitude. With ``pyuvdata``,
    values typed as hera_sim/pyuvdata numbers reproduce hera_sim 4.3.1
    (``G``, ``B``) and :math:`J_p V J_q^H` written in NumPy (``D``, ``X``,
    ``M``) on RadioSim's UVFITS read by pyuvdata 3.2.4 to 3.7e-16 or better;
    read as ``casa_disk`` they were off by 0.13 to 1.46. With ``casa_disk``,
    CASA 6.7.6 ``G``, ``B`` and ``Dgen``/``Dfgen``/``DfLLS`` tables holding the
    typed values reproduce the runs through the Measurement Set to 2.0e-7,
    3.7e-7 and 1.9e-7 (the ``complex64`` floor).
  * **Documentation.** :ref:`jones-value-convention` states the data domain
    and the measured CASA mapping of each term, including the ones that are
    not "unchanged": a CASA ``Xf`` phase is ``-phase_rad`` and sits on feed 0
    (0.194 if entered with the same sign), a per-antenna ``X`` needs a
    compensating ``G`` phase (0.71 without it), CASA applies ``D`` before
    ``X`` (6.3e-2 if the single-term values are used together), CASA ``K`` and
    ``Kcross`` delays have the opposite sign and a reference frequency, and
    CASA's default ``Df`` leakage is linearised (1.04e-2 at :math:`|d|` =
    0.06). The claim that CASA, AIPS and MIRIAD leakages map unchanged is
    withdrawn: AIPS and MIRIAD were never measured. Migration:
    ``docs/migration_guide.md``.

- The m-mode full-sidereal harmonic forward model is
  registered as ``execution.simulator: mmode``. It is a second *complete*
  forward model, not a Jones term, a point-source optimization, a map maker, or
  a new name for the direct sum. The simulator registry is now a whole-``SkyModel``
  strategy boundary: one immutable ``SkySolveRequest`` carries the resolved sky
  model, point arrays, instrument view, beam system, location, time and
  frequency coordinates, receptors, Jones inventory, backend and worker policy,
  and ``Simulator.run()`` calls only the selected registered strategy.
  ``RIMESimulator.solve`` is a thin wrapper around the maintained
  point/HEALPix/hybrid path whose arithmetic, component order, source
  reduction, result bytes and fingerprints are unchanged.
- ``Simulator.build_solve_request()`` returns that immutable request directly.
  ``run()`` now calls it rather than assembling the request inline, so an
  evidence generator or an out-of-band re-derivation consumes exactly the
  inputs a run consumed instead of rebuilding a second, divergent definition of
  the strategy boundary.
- ``execution.mmode``, required with ``simulator: mmode`` and rejected with
  ``rime``, carrying three exact convention literals and the four truncation
  dimensions; and the strict ``obs_time`` full-sidereal variant
  (``mode: full_sidereal``, ``sidereal_samples``, ``integration_fraction``).
  The untagged UTC interval is unchanged and remains the only ``rime`` input,
  so every existing document and every serialized ``rime`` snapshot stays
  byte-identical.
- The exact-turn ``CanonicalEraGrid``: sample centres, exposure edges and the
  cell-centred cycle are built in exact rational arithmetic, and each derived
  radian is one round-to-nearest of ``tau`` times its exact rational with no
  intermediate binary64 step. Earth orientation comes from exactly one bundled
  offline table, with no network lookup and no implicit table selection.
- The frozen-CIRS rigid-ERA frame ``radiosim.frozen-cirs-rigid-era.v1``, with
  one normative arcsecond-to-radian polar-motion conversion, a geocentric CIRS
  anchor, the SOFA passive ``[ITRS] = RPOM0 R3(ERA) [CIRS]`` attitude, and a
  Richardson-extrapolated tangent-transport oracle built from public Astropy
  transforms only.
- Orthonormal Condon-Shortley scalar harmonics and the unpadded
  signed-``m``-major packed block table; analytic point-delta sky coefficients
  and the HEALPix **pixel measure**
  ``a_lm = sum_pix(s_pix * Omega_pix * conj(Y_lm))`` -- the same measure the
  private direct oracle sums, so harmonic-versus-direct agreement tests
  truncation and nothing else; and the scalar baseline transfer ``B_lm`` on the
  **iso-Gauss** quadrature grid (``3 * nside`` Gauss-Legendre colatitude rings
  by ``4 * nside`` uniform azimuths) with its rigid ``exp(+i m alpha)`` rotation
  law.
- One shared horizon predicate. Section 6 requires the private direct oracles
  and the harmonic-transfer kernel to invoke the *identical* implementation of
  the strict ``alt > 0`` factor -- one code object, never a re-derivation -- so
  a horizon-application defect cannot differ between the compared models.
- The operational horizon census as a certified-ceiling scan: a uniform
  ``2**-12``-turn exact partition refined at every retained centre, edge and
  frozen root bound, a root-free rule from the design-frozen derivative ceiling,
  sign-change bisection to a fixed ``1e-11 rad`` enclosure, and probe-sign
  orientation with a magnitude floor. It consumes only the public Astropy
  pressure-zero transform, and a cell that reaches the deep-tangency width with
  neither classification rejects the whole certificate.
- ``SimulationResult.solver`` is a strict tagged union. The ``rime`` arm is
  unchanged; an m-mode result carries ``MModeSolverResultProvenance``, whose
  ``stokes_v_basis_bridge`` is always ``radiosim.stokes-ne-theta-phi.v1`` and
  whose ``tangent_polarization_frame`` is the exact literal
  ``not_applicable_scalar_m1`` for a payload with no linear polarization and
  the six-key canonical block otherwise.
- The m-mode forward model is **full Stokes**.
  ``MModeSimulator.supports_polarization`` is now ``True``, and a resolved
  payload with any non-zero ``Q``, ``U`` or ``V`` takes the polarized execution
  path and reports ``execution_path: "polarized"``.

  - Spin-weighted harmonics and the four-field packed block table in the fixed order ``("I", "+2", "-2", "V")``, with the paired spin-reality
    relation and an unpadded signed-``m``-major layout in which invalid
    ``(l, m, s)`` cells do not exist.
  - The RadioSim-to-Shaw basis bridge as one matrix
    ``D = diag(-1, 1)``: the kernel uses ``D P^X D`` and the sky the matching
    ``U_H = -U``. It is not the east-X permutation, which stays inside
    the antenna Jones matrix, and no additional fitted or configurable ``V``
    flip exists.
  - The **resolved receptor matrix** ``M_p = H_p C_p`` now enters the m-mode
    kernel, from the same ``radiosim.core.jones.receptor`` code objects the
    direct chain uses. Stokes-``I`` results are unchanged by this -- for a
    unitary receptor ``M P^I M^H = (1/2) I2``, so every scalar
    result, digest and gate value is preserved bit for bit -- and it is
    load-bearing for every polarized component.
  - The polarized transfer ``B^(+2) = integral((K^Q - i K^U) {+2}Y_lm)`` and
    ``B^(-2) = integral((K^Q + i K^U) {-2}Y_lm)``, the two ``1/2`` factors on
    the spin pair in the forward per-``m`` product, and the full-Stokes
    frozen-frame direct oracle that the every-run two-tier gate compares
    against.
  - Analytic full-Stokes point coefficients, the polarized HEALPix pixel
    measure, and hybrid addition in the fixed ``("point", "healpix")`` order.
  - ``TangentPolarizationFrame``: the six-key tangent-basis record a polarized
    payload carries, with the ``north_through_west`` source convention
    converted to IAU north-through-east before storage. A polarized m-mode
    input that declares none is rejected with ``mmode_polarization_frame``,
    before backend allocation, output-path creation, or harmonic work.
  - ``MModeSimulator.get_memory_estimate`` overrides the direct-RIME shape with
    Section 9's seven named components, the logical and scheduled dimensions,
    and a one-block minimum that a smaller budget is rejected against before
    allocation.

Changed
^^^^^^^

- **Breaking: the benchmark harness judges parity relative to the cube and
  records whether the compiled kernel ran.** ``compare_to_reference`` used
  ``atol = 1e-12 * max(1, max|V|)``, so below ``max|V| = 1`` the absolute term
  was a fixed 1e-12: measured on a synthetic cube with a 1e-6-of-peak error, it
  accepted the error at ``max|V| = 1e-12`` and ``1e-6`` and rejected it from
  ``1e-3`` up. It now uses ``atol = 1e-12 * max|V|``, floored at the smallest
  normal float64 (2.2e-308) so that only an all-zero reference meets the floor.
  Bright cubes (``max|V| >= 1``) get the same atol as before, so no existing
  record changes there. ``tests/unit/test_backends/test_backend_parity.py``
  uses the same scale. ``BenchmarkRecord.compilation_used`` and
  ``RetracingRecord.compilation_used`` were ``backend.supports_compilation``, a
  capability. They now record use: ``JAXBackend.compiled_calls`` counts calls of
  a ``compile``-d function, ``TimingMeasurement.compiled_calls`` holds the count
  over the timed and traced calls, and ``describe_backend`` takes
  ``timing=`` (keyword only, required). A JAX run that never reaches the
  compiled kernel now reports ``False``; before, it reported ``True``.
- ``pixi run bench`` adds one realistic-array workload,
  ``mwa128_catalogue_point_sky``: 128 MWA tiles (8128 cross baselines), a
  100-source catalogue-like sky, 12 channels and 4 times. It runs on NumPy and
  JAX. Dask is left out as a stated limit: on that array with 16 channels and 6
  times, one Dask ``whole_array`` solve took 7351 s and 14.4 GB peak RSS, and
  NumPy took 29.9 s (2026-12-11, M1 Max). The figures are in
  ``docs/user_guide/backends.rst``, "Realistic-array workload".

- **Breaking:** ``jones.Z.tec`` with ``kind: gradient`` requires
  ``evaluated_at``: ``pierce_point_shell``, ``pierce_point_ground_projected`` or
  ``antenna``. The column was evaluated at the reference ray's ground arc plus
  the antenna's unprojected ground offset, which is no point on the shell: for a
  350 km shell, a (0.05, 0.03) TECU/km gradient and eastward baselines of
  0.1 to 10.8 km seen due East, its differential column was 5.5 % above the
  ground-projected reading's at zenith and 40 % above at 20 degrees elevation,
  and 0.7 %, 5 % and 33 % above the shell reading's at 70, 45 and 20 degrees.
  Each antenna's own ray is now intersected with the shell in three dimensions.
  ``antenna`` keeps the previous differential column, as a stated choice. The
  ``turbulent`` screen uses the same pierce points. The TEC phase constant is now derived
  from CODATA 2022, ``e^2 / (8 pi^2 eps_0 m_e) = 40.308193`` instead of
  ``40.308``, which raises every dispersive phase by 4.79e-6 of itself. A
  missing ``evaluated_at`` or ``ionex.slant_mapping`` is refused with the values
  it accepts. Runs without ``jones.Z`` are unchanged. See
  :doc:`migration_guide`.

- **Breaking: HDF5 schema 6.0.0, and complex256 refused before the run.**
  (a) An HDF5 result stores the per-sample time arrays (``utc_jd1``,
  ``utc_jd2``, ``integration_time_seconds``) once, as the ``coordinates/time``
  datasets. Schema ``5.0.0`` repeated them inside
  ``provenance/resolved_config_json``, one string that the writer's own
  read-back limits to 1 MiB (``HDF5ReadLimits.max_single_string_bytes``); for a
  two-antenna run at 1 s steps from 2025-01-01T00:00:00, 30,434 samples
  published and 30,435 did not (the string was 1,048,580 bytes, and the error
  ``exceeds max_single_string_bytes``). The writer now leaves the three arrays
  out of the stored JSON and the reader puts the dataset values back before it
  recomputes the fingerprints. For that run the stored string is 2,492, 2,495
  and 2,498 bytes at 1,000, 40,000 and 300,000 samples, and 40,000 and
  300,000 samples publish and read back with the same cube, time arrays and
  fingerprints. ``scientific_sha256`` and ``provenance_sha256`` do not change:
  a five-sample solve gave the same two digests before and after, run from the
  same working directory. The reader refuses ``5.0.0`` files with
  ``UnsupportedSchemaVersionError`` and a ``6.0.0`` file whose stored
  configuration repeats any of the three arrays. (b) An output precision of
  ``float128`` (the ``extended`` preset) gives a ``complex256`` result, which
  HDF5, Measurement Set and UVFITS cannot store. ``Simulator.check_result_format``,
  ``radiosim validate`` and config mode now refuse that combination before the
  run, with the new ``UnrepresentableResultDtypeError`` (a
  ``FormatRepresentationError``) naming ``summary_json``, which stores no
  visibilities, as the format that accepts it. Before, only config mode and
  ``radiosim validate`` refused it, and only for Measurement Set and UVFITS; an
  HDF5 run, and a run through the Python API, reached the solve and was refused
  by the writer. That CLI message,
  ``<format> cannot represent the configured output precision``, is replaced
  by the shared one. ``planned_result_dtype`` returns ``complex256`` for
  ``float128`` instead of ``None``. On a platform without ``complex256`` such a
  run was, and still is, also refused at setup (measured on arm64 macOS with an
  analytic beam: ``UnsupportedBeamPrecisionError``); the solve-then-fail path
  was read from the code, not run, since this machine has no ``complex256``.

- **Breaking: booleans and numbers no longer stand in for each other in a
  configuration.** Pydantic's lax mode read ``True`` as ``1`` in a number
  field and ``1``, ``0`` or ``"true"`` as a boolean in a boolean field, and
  YAML 1.1 reads an unquoted ``yes``, ``on`` or ``true`` as a boolean, so
  ``duration_seconds: yes`` ran a one-second observation and ``offline: 1``
  was ``true``. Every configuration model now validates under two rules,
  applied once in the shared model base (``radiosim.io.model_base``) to the
  model's whole schema: a ``float`` or ``int`` position at any depth (inside
  lists, tuples, dicts and unions) refuses a boolean, Python ``bool`` or
  ``numpy.bool_``, with Pydantic's ``float_type`` / ``int_type`` error at the
  field and the message "Input should be a number, not a boolean (true)" (or
  "an integer"); a boolean position accepts only ``true`` / ``false``.
  ``radiosim validate`` lists the refusal as a schema issue naming the field.
  Sky-loader options checked against the loader's own parameter annotation
  follow the same rule, and so do the options checked by hand: the
  ``poisson_confusion`` pairs ``flux_range_jy`` and ``spectral_index_dist``,
  ``nside`` (seven loaders), ``flux_limit`` (``bbs``, ``pyradiosky_file``,
  ``racs``) and ``reference_frequency`` / ``area_sr`` (``poisson_confusion``).
  Those hand-written checks tested ``isinstance(value, bool)``, which
  ``numpy.bool_`` is not, so ``numpy.True_`` passed as ``1``; they now refuse
  both. The same fix applies to the Python arguments that call ``float`` or
  ``int`` after a bare ``bool`` test: ``region`` radii and centres,
  ``subtract_bright_sources`` ``inpaint_lmax`` and
  ``inpaint_max_iterations``, the VizieR ``max_rows`` and
  ``coverage_noise_ratio``. The VizieR ``winner_noise_ratio`` argument, which
  had no check in Python and was only checked in a configuration, is now
  refused unless it is a finite positive number that is not a boolean, like
  ``coverage_noise_ratio``.
  Measured at the parent commit ``f34f5c9`` by walking the core schema of
  every model reachable from ``RadioSimConfig`` and the sky-source and
  sky-region adapters (93 models, 269 number positions, 21 boolean positions):
  96 number positions accepted a Python boolean and 153 more, most of them
  declared ``strict=True``, accepted ``numpy.True_`` as ``1.0``; every boolean
  position but one accepted ``1``, ``0`` and ``"true"``; of the 189
  (loader, option) pairs of the registered sky loaders, 23 number options
  accepted ``true``, the four pair options ``flux_range_jy`` and
  ``spectral_index_dist`` of ``extragalactic_point_sources`` and
  ``poisson_confusion`` accepted ``[true, 2]``, and the boolean option
  ``load_duplicate_partners`` accepted ``1``. After the change none does.
  Nothing else moves: an integer is still accepted in a float field, a field
  that read a numeric string such as ``"1e8"`` still does (65 float and 28
  integer positions, the same set as before), the errors for the non-boolean
  probes ``"xyz"``, ``-1e300``, ``null`` and ``[1]`` at every one of the 290
  positions are unchanged except ``"xyz"`` in a boolean field (now
  ``bool_type`` instead of ``bool_parsing``), the JSON schema of
  ``RadioSimConfig`` is unchanged, and the shipped
  ``configs/receptor_circular_example.yaml`` gives the same
  ``provenance_sha256`` and ``scientific_sha256`` as at the parent when loaded
  from the same path.
  The guard is a Python function run before each number check, so a long
  number list costs about 0.1 to 0.2 microseconds more per element. Measured on
  one machine as the best of five runs: a 1,000,000-index
  ``coverage_footprint`` validates in 478 ms against 282 ms at the parent, and
  a 65,536-channel explicit frequency grid in 70 ms against 57 ms; a bare
  ``list[float]`` of 600,000 items, which has no per-element validator of its
  own, is about 13 times slower (102 ms against 8 ms). The rule is applied by
  rewriting Pydantic's core schema, which is not a public Pydantic interface;
  it was built and checked on Pydantic 2.12.5. A canary model in
  ``tests/unit/test_io/test_config_bool_number_strictness.py`` counts the
  guards in its built schema and probes every container shape, so a Pydantic
  release that changes the schema layout fails that test instead of silently
  turning the rule off.

- **Breaking:** a UVFITS export states two choices where they matter, each
  refused by name before the run when required and missing, and refused for
  any other result format. They are given as ``workflow.uvfits_antenna_numbers``
  and ``workflow.uvfits_precision``, as ``--uvfits-antenna-numbers`` and
  ``--uvfits-precision`` for ``radiosim simulate`` and ``radiosim --config``,
  and as arguments of ``Simulator.check_result_format``, ``Simulator.save`` and
  ``write_uvfits``. See :doc:`migration_guide`.

  - ``uvfits_antenna_numbers``: ``keep`` or ``add_one`` (every number plus
    1). Required when the
    antenna numbers include 0, on which CASA 6.7.6-14 ``importuvfits`` failed
    in every case measured (layouts of 12, 6 and 4 antennas numbered from 0,
    and an ``mwa_metafits`` source with ``correlator_input``); the same files
    numbered from 1 imported. ``add_one`` keeps names, positions and baselines
    with their antennas (a test reads both files with pyuvdata). The file
    records the choice (HISTORY ``uvfits_antenna_numbers=`` and
    ``antenna_number_offset=``, and the projection record's
    ``antenna_number_offset``) and RadioSim's reader subtracts the offset. It
    replaces the warning for antenna number 0 added earlier in this release.
    A Measurement Set needs no such choice: CASA 6.7.6 read 4 RadioSim
    Measurement Sets of 6 antennas numbered from 0 (telescope names VLA,
    EVLA, MeerKAT, HERA) with ``listobs``, ``msmetadata``, ``flagdata``,
    ``split`` and ``tclean``. CASA's own ``exportuvfits`` of those files wrote
    stations 1 to 6 for MeerKAT and HERA, which ``importuvfits`` read back,
    and stations 0 to 5 for VLA and EVLA, on which its ``importuvfits`` then
    failed; that conversion is CASA's, not RadioSim's export.
  - ``uvfits_precision``: ``float32`` or ``float64``. Required when the result
    is ``complex128`` (the ``standard`` preset and ``radiosim simulate``'s
    default), because CASA 6.7.6 ``importuvfits`` refuses a ``BITPIX -64``
    file. A ``complex64`` result is not asked: it is stored in ``float32``
    unless ``float64`` is given, which CASA refuses. Both widths hold the
    result's own ``complex64`` samples, but the phasing runs in ``complex128``
    and only a ``float32`` file rounds it, so the two files differ in value:
    on a polarized 12-antenna ``fast`` run (39,936 parts) 33,792 parts
    differ, by at most ``4.4e-8`` of the largest ``|V|``, and the ``float32``
    file equals the ``float64`` file rounded to nearest. ``float32`` rounds each part of a ``complex128`` result once:
    on a polarized 12-antenna ``standard`` run (39,936 parts) the ``float32``
    file equals the ``float64`` file rounded to nearest in every part, at most
    half a binary32 spacing (``5.9e-8`` of the part) and ``4.5e-8`` of the
    largest ``|V|`` (RMS ``2.3e-9``); the file records
    ``lossy_visibility_conversion=true``.
  - Readers measured: CASA 6.7.6 ``importuvfits`` imports ``float32`` and
    refuses ``float64``; pyuvdata 3.2.1 and 3.2.4 and Astropy 7.1.0 read both;
    eht-imaging 1.3.2 refuses both RadioSim files for another reason (it
    expects Stokes as ``CTYPE3``). CASA puts each antenna's number in
    ``ANTENNA/NAME`` and the file's name in ``STATION``, with
    ``antnamescheme`` ``old`` or ``new``.
  - Files that needed neither choice are unchanged: in a grid of 5 runs
    numbered from 1 with ``fast`` results (6 to 30 antennas, 3 to 40
    channels, one or three diameters) the parent's and the new UVFITS files
    are byte-identical, and in 7 Measurement Sets (including one numbered from
    0 and one ``standard``) all 139 columns but ``HISTORY/TIME`` are
    identical. ``scientific_sha256`` is part of each file's HISTORY and so did
    not change in these runs. A configuration that states neither field keeps
    its configuration snapshot (the fields are left out when unset).
  - Still not budgeted, as before: the UVFITS reader's 262,144-byte bound on
    the whole primary header (measured boundary 3,082 one-character history
    lines on a 3-antenna result).
- **Breaking:** sky regions are three named shapes, ``sky_circle``,
  ``coordinate_range`` and ``sky_rectangle``, and the ambiguous ``box`` is
  retired (D30 items 2 to 12, queue row 81).

  * **Shapes.** ``sky_circle`` is the former cone (great-circle separation
    ``<=`` the radius) under its new name. ``coordinate_range`` takes explicit
    bounds ``ra_min_deg``, ``ra_max_deg``, ``dec_min_deg``, ``dec_max_deg``: a
    minimum right ascension above the maximum wraps through 0, ``0`` to ``360``
    is every right ascension, a declination bound may be a pole exactly and
    the range then holds that pole at every right ascension, and a bound
    outside [-90, 90] is refused naming ``sky_rectangle``. ``sky_rectangle``
    is a rectangle on the gnomonic plane tangent at its centre, with full
    angular ``width_deg`` and ``height_deg`` measured along the east-west and
    north-south axes through the centre, each in (0, 180); its edges are great
    circles and it may hold a pole. What holds at a boundary: a
    ``coordinate_range`` compares a source's radians with ``np.radians`` of each
    bound, so a source placed with ``np.radians(bound)`` lies on the bound and
    is inside (every integer bound checked); a ``sky_circle`` includes a point
    whose separation from the centre, computed in float64, is at most the
    radius, and a ``sky_rectangle`` one whose four edge dot products, computed
    in float64, are not negative, so a point exactly on a circle's or
    rectangle's edge is decided by rounding and can fall on either side.
  * **Refused by name.** ``SkyRegion.box`` and a configuration ``shape: box``
    raise, naming ``coordinate_range`` and ``sky_rectangle``;
    ``SkyRegion.cone`` and ``shape: cone`` raise, naming ``sky_circle``. A
    configuration region without ``shape`` is refused: it used to default to
    a cone. A range from ``360`` to ``0`` (one right ascension, width 0) is
    refused. The Python API refuses what the configuration refuses: a
    ``sky_circle`` radius above 180 deg (it used to mean the whole sky) and a
    centre declination outside [-90, 90], with RadioSim's own message; a
    ``sky_rectangle`` centre outside right ascension [0, 360]. A refused configuration region reports its own error
    only, no longer also "should be a valid tuple". ``ConeRegion`` and
    ``BoxRegion`` are now ``SkyCircleRegion`` and ``CoordinateRangeRegion``,
    with ``SkyRectangleRegion`` new.
  * **Everywhere a region goes.** Every shape has ``contains``, a HEALPix mask
    of its centre-inside pixels, a HEALPix cover, a closed-form ``area_sr``,
    and its exact share of a union's ``area_sr``; the VizieR and RACS server
    queries of fix 50 hold every shape (a rectangle through its
    circumscribing circle, a range touching a pole with every right
    ascension).
  * **Checked independently.** ``sky_rectangle`` membership against wcslib's
    gnomonic projection: 0 disagreements in 200,000 points per rectangle, in
    seven rectangles (mid declination, across RA 0, holding a pole, centred
    on each pole, 170 x 100 deg, 0.2 x 0.1 deg); points 1e-9 inside its four
    edges in, 1e-9 outside out (8,004 each way per rectangle); its area
    against Gauss-Bonnet on wcslib's corners (within 1e-9 relative) and a
    30-digit quadrature of the gnomonic area element (1e-12); its HEALPix mask
    equal to the oracle's centre-inside pixels (six rectangles, ICRS and
    galactic, RING and NESTED, nside 32). Five unions with rectangles against
    a 30-digit quadrature whose edges come from wcslib's corners: 1.6e-16 to
    4.9e-13 relative. ``coordinate_range``: 0 disagreements with plain bound
    comparisons in 200,000 points and the bounds themselves, in five ranges;
    a source placed with ``np.radians`` of an integer bound is inside for every
    one (180 values of each declination bound, 719 of each right-ascension
    bound with and without a wrap), where comparing in degrees lost 12, 12, 14
    and 62 of them (``np.degrees(np.radians(60.0))`` is 59.99999999999999).
  * **Unchanged.** A coordinate range with the bounds of a former box selects
    the same rows and pixels except at a bound itself, where its comparison in
    radians and the box's in degrees can differ in the last bit: the 16 seeded
    draw pins of
    ``tests/characterization/test_region_draw_pins.py`` (circle, range, union)
    are bit-identical, and the recorded VizieR requests of the WENSS and NVSS
    test fixtures are the same text.

- **Breaking:** every VizieR catalogue load states the VizieR server it asks,
  with no default (queue row 131). The setting is ``vizier_host``: a keyword of
  every VizieR loader, ``get_catalog_columns`` and
  ``get_catalog_info(..., live=True)``; a field of ``gleam``, ``mals`` and
  ``lotss`` sources, ``options.vizier_host`` of the other VizieR kinds and
  ``bright_catalog_kwargs.vizier_host`` of a ``realistic_foreground`` source
  whose bright catalogue is a VizieR one (the default ``gleam`` is); and
  ``--vizier-host`` of ``radiosim simulate --sky-model gleam`` and
  ``radiosim status``. A load without it is refused by name before any
  request; a source that loads no VizieR catalogue (RACS, ``test_sources``,
  the diffuse models) is not asked. Every request of a load goes to
  ``https://<vizier_host>/viz-bin/...``: the client is built for the stated
  host, so astroquery's ``conf.server`` and ``astroquery.cfg`` no longer
  choose it and a host outside astroquery's list of mirrors (IDIA's
  ``vizier.idia.ac.za``) is asked like any other. The availability check
  probes the stated host, errors name it, and ``provenance.notes`` record it
  (``vizier/nvss (host=vizier.cfa.harvard.edu)``). Before, every load asked
  astroquery's configured host, ``vizier.cds.unistra.fr`` unless its
  configuration file named another, and CDS answered HTTP 404 on 2026-12-02.
  Request bodies and loaded rows for a given host are unchanged: the 15
  recorded answers, each loaded with ``max_rows=25`` and no region, with
  ``max_rows=25`` in a whole-sky cone and in a whole-sky cone alone (45
  loads), sent the same URLs and bodies and gave the same rows, bands and
  errors as the parent with CfA named in ``astroquery.cfg``; only the notes
  gained the host. Live on 2026-12-02 at 19:07 UTC a 50 mJy ``nvss`` load at
  CfA in a 1 deg cone at (150, +2) deg loaded 10 rows with ``astroquery.cfg``
  naming CDS; at IDIA the same load timed out after 60 s. In
  ``radiosim.utils.network`` VizieR has no default endpoint
  (``SERVICE_ENDPOINTS["vizier"]`` is ``(None, 443)``), and
  ``check_all_services`` probes it only when given ``vizier_host``. The
  shipped ``configs/realistic_foreground_example.yaml`` names CfA. See
  ``docs/migration_guide.md``.
- **Breaking:** every beam with a ``beams.aperture_physics`` block gets a new
  beam-configuration fingerprint. The aperture convention record names the
  transform sign as ``aperture_axes: north_east_azimuth_north_through_east_v2``
  (``v1`` evaluated ``exp(-i k s_perp . u)``, the beam mirrored through the
  boresight; ``v2`` evaluates ``exp(+i k s_perp . u)``), so a result made
  before the sign fix no longer shares a fingerprint with one made after it,
  even where the beam values agree to round-off (a central blockage alone,
  even-``m`` modes). Measured over 14 configurations in fresh processes on
  both trees: the 6 with an ``aperture_physics`` block (blockage with legs,
  tripod, defocus, coma, blockage with defocus, and an aperture with the Ruze
  diagnostic) change every assignment, state, handler and loaded fingerprint
  and ``handler_id``; the model ``definition_fingerprint`` never carries the
  block and does not change. The 8 without one (analytic models, a surface
  error, the Ruze diagnostic, a pointing offset and a shared FITS beam) keep
  every fingerprint byte for byte. The handler ``scientific_fingerprint``
  enters ``scientific_sha256``, so the result digest of every run with an
  ``aperture_physics`` block changes in either solver while its visibilities
  do not. Measured: a ``rime`` run with a uniform 14 m aperture and a 0.15
  central blockage moved from ``e2fa802e…`` to ``11c39089…``, visibilities
  byte-identical (the same run without the block stays ``8ce80c9e…``). Measured on ``mmode`` (the SCI-004
  ``mmode_single_scalar_mode`` family, 2.5 m dish at 50 MHz, with a uniform
  taper and a 0.15 central blockage): ``e0609f1e…`` became ``43cd53ff…``,
  visibilities byte-identical, and the beam snapshots differ only in the
  fingerprints and handler ids. Every ``aperture_physics`` beam that m-mode
  runs is affected: on this release that is every such beam, and once m-mode
  refuses support legs and Zernike surfaces it is a central blockage alone.
  No governed m-mode
  file changed and no characterization pin uses ``aperture_physics``.

- **Breaking:** two ``bbs`` loader rules, decided by the owner on 2026-12-03
  (queue row 139).

  * ``empty_field_convention: oskar`` refuses a row with fewer fields than its
    format line, naming the file and line, as OSKAR's
    ``oskar_sky_load_named_columns`` refuses the file. Such a row used to load
    with the missing fields empty. A short row is refused whatever its flux.
    A file without a format line (DP3's default layout) is read as before:
    OSKAR reads such a file in its numeric layout. ``dp3`` still reads missing
    fields as empty.
  * A format line with a column that has a fixed value (``Type=fixed'POINT'``,
    ``I=fixed'7'``) needs ``empty_field_convention``, which is recorded, since
    DP3 and OSKAR read every row of it differently. Without it the file is
    refused at the format line with both readings named; it used to load
    DP3's reading without a message, or fail with ``could not convert string
    to float`` on a row with a field for the fixed column. ``dp3`` is DP3's
    reading: the column takes no field and every row gets the fixed value.
    ``oskar`` is OSKAR's: OSKAR does not know ``fixed``, so the column takes a
    field of every row, the row's field is read and the fixed value is not
    used; a row with that field loads, one without it is refused.
  * ``flux_limit`` removes rows before ``plain_angle_unit``,
    ``empty_field_convention`` or ``polarization_spectrum`` is required. A
    row whose Stokes I the limit removes is still checked, but no longer makes
    the load fail for want of an option, and an option that only such rows
    would need is refused as unused. An empty Stokes I counts as removed only
    under a limit above 1 Jy, DP3's reading; a row without its Stokes I field
    still needs ``empty_field_convention``, since OSKAR refuses it. A removed
    row is no longer kept until the model is built, so it no longer gives the
    kept rows a zero shape block or a spectral-coefficient table they would
    not otherwise have: the model is the one loaded from the file without it.

- **Breaking:** an ``mwa_metafits`` instrument source requires
  ``antenna_numbering``, with no default: ``tile`` (the TILEDATA ``Tile``
  column, pyuvdata's numbering), ``correlator_input`` (the ``Antenna`` column,
  the 0-based correlator input, which is what the loader used before) or
  ``tile_rank`` (tiles numbered 1 to N in increasing ``Tile`` order, WODEN's
  numbering). The name stays ``TileName``. Antenna order, baseline order and
  number-based ``diameter_overrides`` follow the chosen numbering; the loader
  does not assume the ``Antenna`` and ``Tile`` orders agree. The value is
  recorded in the instrument snapshot's ``source`` block for an
  ``mwa_metafits`` instrument only, and setting it for another format is
  rejected. For an ``mwa_metafits`` run with ``correlator_input`` (the old
  numbering) ``provenance_sha256`` therefore changes, while
  ``instrument_sha256`` and ``scientific_sha256`` do not; the configuration
  and instrument snapshots of other sources keep their keys. Checked against pyuvdata's metafits reader (``tile``), the
  ``Antenna`` column (``correlator_input``) and WODEN's own ordering function
  (``tile_rank``, from its source at commit ``675f261``) on 5 real metafits
  files (pyuvdata's 4 test files and PyFHD's 1088285600, 128 tiles each, tile
  IDs up to 168 and, in one, 1072): all three numberings agree on all 5. In
  those 5 the ``Antenna`` and ``Tile`` orders are the same; a constructed
  metafits whose orders differ is in the tests. See
  :doc:`migration_guide`.
- UVFITS export accepts antenna numbers above 254, up to 16,777,216. pyuvdata
  stores the numbers in single-precision group parameters, which hold every
  integer up to 2**24 exactly; with pyuvdata 3.2.1, a 4-antenna file holding
  16,777,217 was written but could not be read back (``ValueError``), so
  numbers above 16,777,216 are refused before the run. The limit is
  conservative: the review of this change read back 16,777,218, 33,554,432
  and 2,147,483,647, which single precision holds exactly. Measured with
  pyuvdata 3.2.1, numbers up to 1,036 (128 antennas), 2,047, 3,000, 65,535
  and 70,000 (4 antennas each) were written and read back with the same
  numbers and baselines. The 1 to 255 antenna-count rule is removed; see the
  first entry under Added.
- A UVFITS export warns (``UvfitsAntennaNumberWarning``), once per run, about
  two kinds of antenna number, measured with CASA 6.7.6 ``importuvfits`` on
  ``fast`` (single-precision) files:

  - antenna number 0. CASA failed on every such file tried ("SSMIndex::getIndex
    - access to non-existing row 18446744073709551615 in column
    DISH_DIAMETER"): a 12-antenna layout numbered 0 to 11, and in the review a
    4-antenna layout numbered from 0 and an ``mwa_metafits`` source with
    ``correlator_input`` (0 to 5). The same files numbered from 1, and the
    ``tile_rank`` numbering of that source, imported. This warning is
    replaced by the required ``uvfits_antenna_numbers`` choice (see the
    UVFITS export choices entry above); it is no longer given.
  - numbers above 254, as a caution, not a measured failure: CASA imported
    every such file tried, numbered up to 1,036 (128 antennas), 2,047 and
    3,000, and in the review up to 16,777,216, and files of 256 and 300
    antennas. It names a Measurement Set and ``tile_rank``.

  The above-254 warning of the first version of this change was printed twice
  in one ``radiosim simulate`` run, by the pre-run check and by the writer,
  because pyuvdata and Astropy enter ``warnings.catch_warnings``, which resets
  Python's once-per-location record; ``Simulator.save`` now silences the writer's copy
  after ``check_result_format`` has warned. A direct ``write_uvfits`` call
  still warns.
- ``load_diffuse_sky`` (``gsm2008``, ``gsm2016``, ``lfsm``, ``haslam``) and
  ``load_pysm3`` now default to ``brightness_conversion="rayleigh-jeans"``,
  the temperature definition their maps actually carry (pygdsm returns
  antenna temperature and GSM2016 is requested as ``TRJ``; PySM3 output is
  converted to ``K_RJ``). The old ``"planck"`` default read RJ kelvins as
  Planck brightness temperatures, lowering flux density by ``x/(e^x - 1)``
  with ``x = h nu / k T``. Measured on the pygdsm maps (CMB excluded), the
  whole-sky flux deficit was at most 0.001% at 100-150 MHz, about 0.03% at
  408 MHz, 0.4-0.8% at 1 GHz, 1-3% at 1.4 GHz and 72-82% at 5 GHz; single
  cold pixels lost up to 82% already at 1.4 GHz (GSM2016). The package-wide
  default has since become ``rayleigh-jeans`` too (next entry), so a diffuse
  model and a point catalog now share a label by default.
- **Breaking:** the default Stokes-I ``brightness_conversion`` is now
  ``"rayleigh-jeans"`` everywhere a default exists: the ``SkyModel``
  container, ``sky_model.brightness_conversion`` in YAML, ``fits_image``,
  ``pyradiosky_file``, ``skyh5_multifile``, ``bbs``, every VizieR and RACS
  catalogue loader, ``test_sources`` and ``poisson_confusion``, the
  ``create_*`` factories, ``combine_healpix`` and the empty-combination
  fallback, and the ``method`` of ``brightness_temp_to_flux_density`` /
  ``flux_density_to_brightness_temp``. Radio maps in kelvin are
  Rayleigh-Jeans brightness temperatures, ``T_RJ = c^2 I / (2 k nu^2)``; the
  old ``"planck"`` default read them as thermodynamic temperatures. Every
  HEALPix visibility of a map that never declared a convention changes: a
  uniform 5 mK sky at 120 MHz rose by 1/0.53 (the Planck value was 0.53 of
  RJ), a 100 K sky at 150 MHz by 3.6e-5, and a mean-subtracted map, whose
  negative pixels Planck zeroed, changes completely (the audit measured an
  autocorrelation off by 17x, and a zero-mean 21-cm FITS cube's XX off by
  80-89%). ``"planck"`` remains available as an explicit opt-in.
- **Breaking:** an explicit ``brightness_conversion="planck"`` now rejects
  every Stokes-I pixel with ``T <= 0`` or a non-finite value with a
  ``ValueError`` naming the pixel count and the convention, wherever the map is
  converted: the HEALPix solver (over the whole map at every simulated
  channel, before any visibility work), HEALPix combination, HEALPix-to-point
  conversion and per-pixel spectral-index fitting, and
  ``subtract_bright_sources``. Those sites previously zeroed such pixels
  silently. The inverse Planck conversion likewise rejects negative or
  non-finite intensities (combination read-back, point-to-HEALPix
  rasterization, FITS ``Jy/sr`` Stokes I) and maps an exactly empty 0 Jy pixel
  to 0 K; a map holding such 0 K pixels cannot then be simulated under
  Planck. An unknown conversion name now raises instead of falling through to
  Planck.
- ``realistic_foreground_sky`` defaults are now self-consistent. The default
  ``bright_catalog_flux_min_jy`` (``DEFAULT_BRIGHT_CATALOG_FLUX_MIN_JY``, also
  the YAML default) rises from 2.0 to 3.3 Jy: the default ``haslam`` template's
  2 Jy subtraction cut at 408 MHz scales (alpha = -0.7) to 3.294 Jy at the
  default ``gleam`` catalog's 200 MHz, so the old defaults failed the recipe's
  own threshold-chain check. The recipe's ``brightness_conversion`` default
  is now ``rayleigh-jeans``, matching its diffuse templates.

Fixed
^^^^^

- **Squinted antennas with different feeds no longer share one beam.** The
  solver caches each antenna's ``E`` by ``BeamSystem.response_key()``, which
  named only the receptor basis and ``feed_rotation_rad``. Two squinted antennas
  with general pairs that shared the second feed's orientation, or with an ``x``
  and a ``y`` single feed at one orientation, had equal keys and different
  ``E``, so the second was given the first one's beam (at 1.5e8 Hz with a 2
  degree offset per feed, ``max|E_0 - E_1|`` over three directions was ``0.15``
  for one such couple of pairs and ``0.36`` for the single feeds). The key now
  carries the whole geometry. Ideal pairs were not affected and keep their keys.
- **Point and HEALPix conversion** (``materialize_healpix_model``,
  ``materialize_point_sources_model``, the functions beneath them, and the
  point contributions of a ``healpix_map`` combination). Old values below were
  measured on ``730a354``.

  - Point-source Q/U are parallel-transported to the pixel centre when they are
    binned, in ICRS and Galactic maps. A map's Q/U are written, and read by the
    HEALPix solver, in the North/East basis of the pixel centre, but each
    source's values were binned as they stood at its own position. Sample:
    20,000 directions uniform on the sphere (NumPy ``default_rng(50)``) and
    four near the poles and the RA wrap, one source kept per pixel. Metric: the
    largest error of the pixel's polarization angle against a Rodrigues
    rotation of the polarization direction. It was 0.43 degrees at 20 to 40
    degrees of declination and 2.9 at 60 to 80 (NSIDE 64), and 45 and 28 at 85
    to 90 (NSIDE 16 and 64); it is now at most 2e-14 degrees at NSIDE 16, 64
    and 256 over the same declination bands. Polarized maps made from sources
    away from pixel centres change; I and V do not. The transport is the one
    ``regrid_healpix_model`` already used, now shared
    (``polarization_transport.great_circle_transport_angle``).
  - **Breaking:** HEALPix-to-point conversion keeps zero and negative Stokes-I
    pixels with their Q/U/V. It kept positive pixels alone, so a zero-mean
    Rayleigh-Jeans map became a positive sky and lost the polarization of the
    rest. Sample: NSIDE 8, 100 MHz, I drawn with a 100 K standard deviation and
    its mean removed, Q and U with 30 K. 383 of 768 pixels were kept, the total
    I went from 0 (8.6e-12 Jy of rounding) to 156,279 Jy and the sum of ``|Q|``
    from 94,517 to 45,828 Jy; all 768 pixels and both sums are now kept. Only a
    pixel that is exactly zero in every map and channel is left out. A
    non-finite or ``healpy.UNSEEN`` pixel raises ``ValueError``; NaN and
    ``UNSEEN`` pixels were skipped silently. The test
    ``test_negative_temperatures_ignored`` had fixed the old count and is
    replaced.
  - **Breaking:** the converted sources carry the map's values at every channel
    in a ``PointSpectrum`` instead of a least-squares power law per pixel, and
    their ``spectral_index`` is 0 and unused. Q, U and V also keep each
    channel's own value instead of following Stokes I. Sample: 768 pixels at
    100, 150 and 200 MHz with log-slopes from -3 to -2 and log-curvatures
    within 0.5. The largest relative Stokes-I error was 5.6e-2 at 150 MHz and
    6.5e-3 at 200 MHz and is now 0. Such sources have no value between or
    outside the map's channels: a request there raises, where the fit
    answered. A closed-form catalogue combined with a converted map is
    evaluated at the map's channels. The ``mmode`` solver refuses a converted
    map with ``mmode_public_spectrum``; it took the fitted one.
  - For a zero-mean, fully polarized NSIDE 4 sky with two independent channels,
    the HEALPix solver on the map and the point solver on the converted sources
    now agree to 3.1e-16 of the largest visibility (ICRS and Galactic maps, two
    antennas, ``celestial`` receptors).
  - **Breaking:** ``clear_other`` is removed from ``materialize_healpix_model``
    and ``materialize_point_sources_model``. ``clear_other=False`` returned a
    model holding the same emission as points and as a map, and a hybrid sky is
    the sum of the two, so it was simulated twice. The input model is never
    changed, so it still holds the original payload.
  - ``SkyModel.check()`` accepts a negative flux on a sampled spectrum.
- The benchmark harness computed a Dask graph twice per timed call, once in
  ``synchronize`` and again in ``to_numpy``, because it dropped the
  synchronized result. Measured on the 2-antenna point workload, 7 harness calls
  computed 8 graphs. It now keeps the synchronized array.
- The run banner printed ``dask-cpu`` for ``dask-cpu[whole_array]``: Rich
  read the bracket as markup. ``print_table`` now prints keys and values
  as plain text.
- ``examples/scripts/simple_simulation.py`` offered ``--backend dask`` with
  no way to choose the chunks, so that choice always failed setup. It adds
  ``--dask-chunks`` (``whole_array`` or a byte count) and passes it to the
  built-in and YAML paths.

- **G and M validation, gain-process numerics (queue row 59).**

  * ``jones.M`` on an autocorrelation must be Hermitian positive semidefinite:
    ``m10 == conj(m01)``, non-negative parallel hands, and ``|m01|^2 <=
    m00 m11`` (four ulps of slack). An autocorrelation ``<e e^H>`` is
    Hermitian PSD for any instrument, and ``M o V`` stays so for every such
    ``V`` exactly when ``M`` does (Schur). Before, only a complex parallel
    hand was refused: the tier-7 matrix ``[[1.4, 0.6-0.3j], [1.2+0.5j, 0.7]]``
    left the corrupted autos 1.8 % of the cube's scale away from Hermitian,
    and ``[[-0.5, 1], [1, 1]]`` gave a negative auto. Cross baselines are
    unconstrained. Pin P6 is rewritten: the tier-7 closure tests keep the
    non-Hermitian matrix on the cross baseline and give the autos its
    Hermitian form (``[[1.4, 0.6-0.3j], [0.6+0.3j, 0.7]]``; and
    ``[[1.2, 0.8+0.1j], [0.8-0.1j, 1.1]]`` for the accumulation test, was
    ``m10 = 0.9-0.2j``).
  * Every real ``G`` amplitude factor must stay positive. ``amplitude_error``
    (array-wide and per feed) must exceed ``-1``; resolution refuses a
    scatter draw, an elevation gain, a fluctuation sample, or a time model
    anywhere between the first and last sample (the exact interval minimum,
    so a sinusoid that dips below zero between two integrations is refused)
    at or below zero. Before, ``amplitude_error: -1`` zeroed the antenna and
    a drift through zero flipped the cross-baseline visibility (measured:
    ``XX(0,1)`` became ``-0.5`` times its clean value while the
    autocorrelation showed ``0.25``).
  * ``G`` time models read ``t - t0`` at run samples from the grid's
    two-part UTC Julian date. The one-part MJD difference was off by up to
    3.2e-7 s on an 8-hour, 1-second grid. Measured on the fixture: a
    ``linear_drift`` cube moves by 4.5e-11 relative and a 36 s
    ``sinusoidal`` cube by 1.2e-8, so those documents get new
    ``scientific_sha256`` values.
  * A gain-process window is summed contiguously. NumPy laid large draw
    arrays out index-axis first (from 26 antennas for one 641-point
    window), so the same value was summed in a different order depending on
    the run around it: a ``squared_exponential`` value differed by 1.8e-15
    between a 2-sample and a 12-hour run at 50 antennas. Values at 26 or more
    antennas move by up to 1.8e-15 (``exact``), 1.3e-15 (``slot_hold``).
  * ``sampling: exact`` evaluates all samples together, bit-identical to the
    sample-by-sample walk (191520 values at 26 to 164 antennas, 96000 at 2
    to 20): 0.53 ms per sample at 50 antennas against 33 ms before
    (``slot_hold`` 0.17 ms), M1 Max, 200 samples at 10 s, ``tau = 900 s``.
  * A UVCal ``time_range`` end is compared with the table's one time
    tolerance, ``1e-9`` day, so a file ending on the last run time is no
    longer refused (the JD round trip moves a time by up to 2.3e-10 day).
  * ``jones.G.table.unused_antennas`` is required: ``ignore`` or ``refuse``
    an antenna the file lists but the run does not use (owner question Q13).
  * Documents unaffected by these rules keep their cube bytes and all four
    fingerprints (measured, same working directory: no ``jones:``, G
    amplitude and phase, B polynomial, Kd, a Hermitian M, G scatter, G
    squared-exponential and exact OU fluctuation).
  * Docs: ``g_el`` is a voltage factor (``elevation_curve: [1.1]`` scales
    the cube by 1.21); antenna gains and ``Kd`` keep the parallel-hand
    closure phase only when every antenna's receptors are in the output
    basis (measured 1.0e-3 rad with one circular antenna in a linear
    output); ``B`` and ``D`` polynomial defaults run between the first and
    last channel centres; the tabulated ``B`` spline is not-a-knot.

- **The HEALPix solver reads every brightness label of the sky model.** It
  read only ``brightness_conversion`` (Stokes I). Now Stokes Q/U/V follow
  ``polarization_brightness_conversion``: under ``planck`` each Stokes map is
  the temperature ``T_X`` with ``X_nu = B_nu(T_X) Omega_pix``, the reading
  ``materialize_healpix_model`` and ``materialize_point_sources_model`` already
  use, and a Q/U/V pixel that is not finite and strictly positive at any
  simulated channel is refused before any visibility work.
  ``coherent_brightness_conversion=True`` now reads Stokes I and Q/U/V with
  Rayleigh-Jeans, as those two conversions do; the solver had read Stokes I
  under the model's own label. The hybrid driver passes the model through, so
  it is covered too. Measured on a 12-pixel nside-1 map, one channel, the
  default test array: a Planck-labelled Q/U/V map read as Rayleigh-Jeans was
  off by 5.7e-4 of the largest cross-hand visibility at 50 MHz
  (``T_Q`` 1 to 3 K) and by 0.82 of it at 1.4 GHz (``T_Q`` 25 to 75 mK); a
  coherent Planck-labelled Stokes-I map was off by 1.4e-5 (50 MHz, 50 to
  200 K) and 0.38 (1.4 GHz, 50 to 200 mK) of the largest visibility. Both are
  now equal to the cube of a Rayleigh-Jeans model holding the closed-form
  equivalent temperatures to 2.6e-16 of the largest visibility, and the
  coherent cubes are bit-identical to the Rayleigh-Jeans ones. HEALPix
  combination still refuses polarized maps not labelled ``rayleigh-jeans``.
- **Breaking:** ``calculate_visibility_healpix(..., output_units="K.sr")``
  with polarized maps and ``include_polarization=True`` raises ``ValueError``.
  It returned the Jy cube, bit-identical to ``output_units="Jy"``. The
  Stokes-I path keeps ``K.sr``. ``Simulator`` runs always ask for Jy and are
  unaffected.
- **Breaking: an unseeded random sky source needs a stated reading.** A
  ``test_sources`` source with ``distribution: random``, a
  ``poisson_confusion`` or ``extragalactic_point_sources`` source, or a
  ``realistic_foreground`` source with ``confusion_flux_range_jy``, written
  without a ``seed``, drew one from OS entropy and kept it only in the sky
  model's ``provenance.rng_seed``; no result or file recorded it, so the run
  could not be repeated. The new ``sky_model.unseeded_random_sources`` states
  the reading: ``refuse``, or leaving it out, refuses the document;
  ``draw_and_record`` draws the seed at setup and writes it into the result's
  resolved configuration as that source's ``options.seed``. Rerunning the
  document with that seed gives a bit-identical cube and the same
  ``scientific_sha256`` (checked on three random test sources plus a full-sky
  Poisson confusion draw over 5 to 10 Jy at 154 MHz, on the default test array).
  The seed enters ``provenance_sha256`` only. A document without the key keeps
  both fingerprints (the key is left out of the dump and the resolved echo when
  absent). Every shipped configuration already seeds its random sources.
- ``sky_model.flux_unit`` now scales ``flux_limit``, ``flux_min`` and
  ``flux_max`` inside a source's nested loader options (``bright_catalog_kwargs``,
  ``diffuse_kwargs``), as it scales the same names at the top level of a source.
  A ``realistic_foreground`` document with ``flux_unit: mJy`` and
  ``bright_catalog_kwargs.flux_limit: 500`` sent the catalogue loader a 500 Jy
  floor; it now sends 0.5 Jy, on both the ``Simulator`` path and
  ``to_loader_request``.
- **Breaking:** ``Q``'s time-smearing fringe rate now follows the apparent
  motion of each direction as the solvers compute it (Astropy ``AltAz`` under
  the pinned IERS table): rotation about the Celestial Intermediate Pole at the
  Earth-rotation-angle rate, polar motion and the precession-nutation rate
  included, plus the drift of velocity aberration (mostly diurnal). It rotated
  the sky rigidly about the geodetic site pole at a fixed 7.2921150e-5 rad/s,
  which missed Astropy's direction rates by up to 3.4e-6 of the rotation rate
  (376 to 380 sources above 20 deg altitude on each of three dates, latitude
  -30.72 deg): polar motion 1.6e-6 to 2.2e-6 rad of pole offset, diurnal
  aberration 1.3e-6, the drift of annual aberration 2.6e-7 to 2.8e-7,
  precession and nutation together 6.6e-8 to 9.5e-8, the rate constant only
  1.7e-8 to 2.6e-8; the geodetic latitude was correct. The new law meets those
  rates to 1.8e-10 on 2025-01-01T00:00 UTC, when the Sun is below the horizon.
  On 2025-06-15T13:30 and 2026-03-01T06:00 the Sun is up and its light
  deflection, which the law does not differentiate, sets the residual: at most
  6.0e-10 for sources more than 30 deg from the Sun, 1.4e-8 beyond 5 deg, and
  4.9e-7 for the nearest source sampled (0.8 deg; about 6,550 sources above
  20 deg altitude per date). Against the fringe averaged over the
  integration at Astropy's positions, the time envelope was off by 4.0e-7 to
  5.3e-7 and is now within the first-order model's own floor: 1.4e-11 and
  6.5e-11 (9 km baselines, 1 s, 150 MHz; floor 2.3e-10, zenith drift and a
  tracked centre) and 4.0e-9 and 4.9e-9 (0.9 km, 10 s; floor 2.3e-8). The
  tracked phase centre's rate uses the same law for ``s0``. The motion is
  evaluated once per sample on the host (``apparent_sky_motion_enu``).
  ``SmearingFactorJones`` takes ``longitude_rad``, ``latitude_rad`` and
  ``height_m``, records the site in ``get_config()``, and
  ``EARTH_ROTATION_RAD_PER_S`` is removed. Every cube with
  ``jones.Q.time_smearing: true`` changes; no characterization pin holds one.

- **The sky-combination disjointness check.** Reproduced on ``8670780``
  with a script of two-input checks (``check_physical_disjointness``, policy
  ``error``) on NSIDE 8 maps and four-source catalogues:

  - Hybrid inputs are checked. Each input contributes a diffuse layer (its
    map) and a point layer (its sources), and every layer pair from two
    inputs is checked; a hybrid's map was never treated as diffuse, so a
    hybrid with an unsubtracted map plus a catalogue passed. Two catalogues
    that share sky are now refused unless their completeness bands, scaled to
    one frequency with ``subtraction_scaling_alpha``, do not overlap; they
    always passed. Two maps still always pass, now as a stated rule:
    provenance does not name a map's emission components. Inputs whose
    ``coverage_footprint`` values share no pixel pass before any rule; a
    full-sky input, or one with no footprint, shares sky with every other.
    **Breaking:** two catalogues with overlapping or undeclared bands on
    shared sky, and a hybrid beside a catalogue, now raise under ``error``.
  - Rule 2.2 (a map subtracted at a reference frequency, beside a catalogue)
    passes only when the scaled threshold equals the catalogue's
    completeness floor (relative 1e-12). Its gap branch was unreachable: a
    4 Jy threshold beside a 10 to 20 Jy catalogue passed, losing every source
    from 4 to 10 Jy. ``realistic_foreground`` applies the same rule before
    any download: ``bright_catalog_flux_min_jy`` (and a ``flux_limit`` sent
    in ``bright_catalog_kwargs``) must equal the template's cut scaled to the
    catalogue's frequency with alpha -0.7, and a floor above it is now refused
    with the scaled value in the message, as one below it already was. For
    ``haslam`` and ``gleam`` that is ``2 * (200/408)**-0.7`` =
    3.2943604304344283 Jy; the former 3.3 Jy floor lost 4 GLEAM EGC sources
    whole-sky (``Fpwide`` 3.2947 to 3.2997 Jy, 13.19 Jy in total), counted on
    the CfA mirror's recorded answer of 2026-11-26 down to 3.0 Jy. The shipped
    ``configs/realistic_foreground_example.yaml`` now states that floor
    (it stated 3.5 Jy). **Breaking:** a floor above the scaled threshold now
    raises, in the combination and in the recipe.
  - ``SkyProvenance`` refuses an unordered ``flux_completeness_jy`` (it
    accepted ``(5.0, 3.0)``; a unit test reached the gap branch only through
    that inverted band, and now tests the real gap) and an unordered or
    negative ``angular_resolution_rad`` (it accepted ``(1.0, 0.1)``).
  - Rule 2.3 is removed. It passed a map with no source subtraction whenever
    the map's largest angular scale was below the catalogue's smallest: a
    map with ``theta_max`` 2e-4 rad beside a catalogue with ``theta_min``
    5.8e-4 rad passed, though the map still held every source. **Breaking:**
    that pair is now refused.
  - A merged ``angular_resolution_rad`` is the union of the inputs' ranges.
    It took the smaller upper bound: (1 deg, pi) and (2', 10') merged to
    (2', 10').
  - A catalogue with no map need not declare a ``monopole_convention``. An
    undeclared catalogue beside a fully subtracted map was refused under
    ``error``; a map that declares none still is.
  - New ``monopole_convention: no_monopole`` for a component with no
    sky-average level of its own (CMB anisotropy). It combines with every
    convention; ``mean_subtracted`` beside an absolute map is still refused.
  - New ``SkyProvenance.cmb_brightness`` (``rayleigh_jeans``,
    ``thermodynamic`` or ``linearized``, the values of the diffuse loaders'
    ``cmb_brightness``). When two or more inputs carry CMB
    (``absolute_with_cmb`` or a declared form), different forms are refused
    under every policy and an undeclared one follows ``mixed_model_policy``.
    For the 2.725 K monopole the three give 2.721402, 2.725000 and 2.724998 K
    at 150 MHz and 1.065039, 2.725000 and 2.179453 K at 94 GHz (closed forms,
    SciPy CODATA constants).
  - Two ``absolute_with_cmb`` inputs are refused only where they share sky.
    North and south half-sky patches of 3 K and 4 K, each declaring the CMB,
    were refused even with ``assume_disjoint``; they now combine to 3 K and
    4 K in their own pixels, their full-sky union included. Overlapping
    footprints, an unknown footprint or a full-sky input beside another
    carrier are still refused under every policy.
  - ``merge_monopole_in_intensity`` returns ``None`` for any non-finite
    declared monopole. A NaN or infinite Rayleigh-Jeans value with a Planck
    target raised ``ValueError``.
  - A single hybrid input prepared as a ``healpix_map`` has its sources
    binned into its own map. It kept its point payload and returned the map
    unchanged: a 2 K map with a 100 Jy and a 30 Jy source added 0 Jy to the
    map; it now adds 130 Jy at 150 and 160 MHz (to a relative 1e-12, read
    back with the Rayleigh-Jeans law).

- **Combining sky models into a HEALPix map, and regridding one.** Five
  defects, each reproduced on ``f34f5c9``:

  - A hybrid input's point sources are now binned into the combined
    ``healpix_map`` (nearest pixel, the rule ``materialize_healpix_model``
    uses). They were dropped: a hybrid of a 0 K map and a 100 Jy source,
    combined with a 1 K map, added 0 Jy at 150 and 160 MHz.
  - Two inputs that each declare ``monopole_convention: absolute_with_cmb``
    are refused, under every ``mixed_model_policy`` and with
    ``assume_disjoint``, with guidance to keep the CMB in one input, when
    their footprints overlap or are not known (narrowed by the next entry to
    leave disjoint patches alone). Full-sky maps of 3 K and 4 K combined to a
    7 K map labelled ``absolute_with_cmb``, counting the CMB twice.
    **Breaking:** such a combination now raises ``ValueError``.
  - ``regrid_healpix_model`` drops the pixel index array of a map whose
    ``hpx_inds`` lists every pixel in order. It kept the array sized for the
    old NSIDE, and regridding such a map from NSIDE 8 to 4, RING or NEST,
    raised a validation error. Partial or reordered maps are still refused.
  - ``regrid_healpix_model`` regrids Q and U as a spin-2 field: each value is
    parallel-transported into the basis of the pixel it is averaged into or
    copied to. V stays a scalar. Sample: the field of
    ``test_sky_combine_into_map.py`` (T, E and B harmonic coefficients drawn
    as complex standard normals with NumPy ``default_rng(1)`` for l from 2 to
    24, each times ``exp(-(l/6)**2)``), synthesized by healpy at both
    resolutions. Metric: the largest ``|P_regridded - P_true|`` within 15
    degrees of either pole, over the largest ``|P_true|``. It was 8.7e-2
    (NSIDE 32 to 16) and 7.7e-2 (64 to 32) with ``ud_grade`` on Q and U
    separately, and is now 4.0e-3 and 1.7e-3. With seeds 2 and 3 of the same
    spectrum the two-scalar figures are 3.8e-2 to 6.5e-2 and 3.0e-2 to
    6.1e-2, the new ones 4.1e-3 to 5.2e-3 and 1.7e-3 to 2.4e-3; other spectra
    give other values. Over the whole sky the seed-1 field's largest error is
    now 1.16e-2 and 5.5e-3, against 1.16e-2 and 5.4e-3 for a scalar field
    regridded by ``ud_grade`` on the same grids (the smoothing of pixel
    averaging). Regridded Q/U values change wherever the
    basis turns across a pixel.
  - Declared ``monopole_k`` values are merged as intensities at the first
    channel of the combined grid and read back in the target label. Planck
    monopoles were added in kelvin: Planck 50 mK + 30 mK gave 0.08 K, while
    the Planck temperature of the summed intensity is 0.07976 K at 10 MHz,
    0.07657 K at 150 MHz and 0.06290 K at 1 GHz (errors 2.4e-4, 3.4e-3 and
    1.7e-2 K). Inputs whose labels differ from the target now get a merged
    value instead of none.

- **Observability geometry.** The planner, its snapshots and the drift-scan
  lightcurve now place the zenith and every sky direction with Astropy's
  pressure-zero ``ICRS -> AltAz`` at the sample's UTC instant, under the pinned
  IERS table, as the solvers do. They used the apparent sidereal time as the
  zenith's ICRS RA and the geodetic latitude as its Dec; against
  ``AltAz(alt=90 deg) -> ICRS`` that zenith was off by up to 1221 arcsec over
  four sites (HERA, LOFAR, MWA, the South Pole) and three dates from
  2000-01-01 to 2026-06-15, and is now within 1e-6 arcsec. An LST window (and
  each lightcurve LST) is placed at the first UTC instant at or after its
  ``beam_evaluation_time_mjd`` with that apparent LST, because an LST alone
  does not fix the zenith among the ICRS sources. The ``beam_threshold``
  footprint keeps directions at or above half the beam's true peak, not at an
  absolute power of 0.5: for a Gaussian of peak 0.8 and sigma 5 deg its
  radius was 4.83 deg against the closed-form 5.887 deg. The beam projection
  and the lightcurve beam are relative to that true peak (a hemisphere search
  refined by Nelder-Mead, ``reference_beam_peak_power``) instead of the
  largest sampled value; on a 2-degree grid with a sigma 2 deg, peak 0.8
  Gaussian the best node read 0 dB where the closed form gives -0.27 dB, and
  ``power_db`` now agrees with the closed form within 1e-9 dB.
  ``visible_fraction`` is a time-weighted (trapezoidal) share of the window, so
  a short last interval no longer counts as a full step. The lightcurve reads
  the map's own ordering and frame: on an nside-32 sky the NEST copy differed
  from the RING copy by up to 314 % and a Galactic-sampled copy by up to
  366 %, and both now match a direct healpy and Astropy sum within a relative
  1e-10. ``draw_observability_overlay`` and ``draw_za_rings_on_figure`` pass
  their ICRS points to healpy as ``coord="C"``, so healpy rotates them into the
  axes' frame (they were drawn unrotated on Galactic axes), and refuse an axes
  drawn without a ``coord``. The sky plotters now declare the map's own frame
  to healpy, and a ``coord`` letter different from it rotates the map instead
  of only relabelling it. Breaking: ``ObservabilityPlan`` gains
  ``track_utc_mjd``, ``track_dec_deg``, ``beam_time_reference_utc_mjd`` and
  ``beam_time_reference_dec_deg`` and no longer checks a zenith against its
  LST; ``compute_beam_power_on_full_sky_grid`` and
  ``compute_beam_map_on_healpix`` take the site and UTC instant instead of a
  zenith RA/Dec, and the latter the map's ``nest`` and ``coordinate_frame``.

- **Plots.** The sky plotters and the power-spectrum, cross-spectrum and
  multipole-band diagnostics hand healpy RING-ordered maps: a NEST map was
  drawn and transformed as if RING, which on an nside-16 sky put the
  ``plot_healpix_map`` image off by up to 3.2 K (map range 8.4 to 13.0 K) and
  the drawn ``C_l`` off by up to 368 %; both now equal healpy on the RING map
  within a relative 1e-10. The drift-scan lightcurve's ``integrated_flux`` is
  replaced by ``beam_integral`` in ``beam_integral_unit`` ``"K sr"``
  (each pixel weighed by its solid angle): the old pixel sum for a uniform
  1 K sky grew from 4.1 at nside 8 to 26.9 at nside 32; a uniform sky now
  gives its brightness times the beam solid angle within 2e-3 at nside 32 and
  64. The observability renderer's beam colour bar shows the -40 to 0 dB
  range the overlay is painted with (it ran from the grid minimum, -126 dB in
  one plan). Grid images in the observability renderer and
  ``create_rgba_overlay`` sit on cell edges, half a step outside the first and
  last sample centres (on a 2-degree grid the first and last columns were
  drawn 0.99 degrees inside their true positions); the result heatmaps span
  each sample's integration interval and each channel's width, so a single
  sample no longer gives a zero-size image, and a grid whose cells differ in
  width or leave gaps is drawn one cell at a time instead of stretched.
  ``detect_beam_features`` measures ``hpbw_deg`` as the full width at half
  the profile peak and ``radius_minus10_deg`` 10 dB below the peak: for a
  10-degree Gaussian it gave 5.0 (the half width) at peak 1 and 0.625 at
  peak 0.5. ``azimuthal_radial_profile`` takes a required ``nest``. Removed:
  ``radiosim.visualization.gsm_plots`` and its ``diffused_sky_model``, which
  nothing called, which fixed the HERA declination and a 5-degree field
  whatever the arguments, and whose job ``plot_observability`` with
  ``background_layer="diffuse"`` does.

- **Azimuth at a polar site and small angular separations.**
  ``utils.coordinates.radec_to_za_az`` divided by the cosine of the site
  latitude, so at exactly +90 or -90 degrees it returned 90 or 270 degrees for
  each of six test sources spread over right ascension; it returned azimuth 0
  for every direction within 1e-6 rad of the zenith at any site. It now takes
  the arctangent of the direction's east and north components: at a pole
  azimuth is the limit along the site's own meridian, continuous with sites
  next to it, and 300 random directions 1e-9 rad from the zenith have it right
  to 8.2e-16 rad. ``angular_separation_deg`` took an arccosine, which cannot
  resolve a few milliarcseconds near 0 and 180 degrees: over 200 random pairs
  its largest error was 2.1 mas at a 1 mas separation and 3.4 mas at 1 mas
  short of 180 degrees, and is now 8.9e-16 mas and 1.3e-7 mas (180 degrees
  itself is stored to 5e-8 mas). The observability planner uses both, so at a
  polar site it evaluated the reference beam at those azimuths.
  ``core.jones.beam.compute_beam_power_on_radec_grid`` had its own copy of the
  azimuth formula, with the same 90 or 270 degrees at a pole and the same
  azimuth 0 near the zenith; it now calls ``radec_to_za_az``.

- ``plot_frequency_waterfall`` draws its left panel on a log colour scale when
  every value is positive (Stokes I). The linear scale ran from the faintest to
  the brightest pixel, and on a sky map a few bright pixels set the top of the
  scale, so nearly the whole panel came out in the bottom colour. Maps that
  change sign (Q, U, V) keep the linear scale, and the mean-subtracted panel is
  unchanged.

- ``plot_flux_histogram`` on its default log axis no longer drops the
  faintest or brightest source. Its bin edges came from
  ``np.logspace(log10(min), log10(max))``, and ``10**log10(x)`` need not give
  back ``x``: on a GLEAM model of 4,293 sources the last edge came out one ulp
  below the brightest flux (195.73714 Jy), so that source fell outside every
  bin and the bars summed to 4,292 under a label of ``N = 4,293``. The edges
  are now clipped to the data minimum and maximum, with the end points set
  exactly; otherwise the plot looks the same. One source, equal fluxes, or
  fluxes less than 1e-6 dex apart get bins over an explicit range of 0.05 dex
  either side of the data, since a zero-width span has no usable log edges.
  ``N`` and the median line now use the sources drawn in the bars, and the
  label names any left out (non-positive fluxes on the log axis, or
  non-finite ones) instead of counting them. The spectral-index,
  pixel and fractional-polarisation histograms pass a bin count to
  Matplotlib, whose edges include both end points, and were not affected. New
  tests count the bars against the number of sources for the flux histogram
  (log and linear) and the spectral-index and pixel histograms.

- **Install instructions no longer install the wrong package.** The README,
  :doc:`installation`, the backend guide and the migration guide told readers
  to ``pip install radiosim``, and ``pyproject.toml`` named
  ``radiosim.readthedocs.io`` as the documentation. The name ``radiosim`` on
  PyPI and on Read the Docs belongs to a different project. The install route
  is now a clone with ``pixi install`` (Linux x86-64 and macOS on Intel or
  Apple silicon; Windows is not supported), or ``pip install`` from the GitHub
  URL, which was checked on 2026-12-08 on macOS (Apple silicon) with Python
  3.12 and gives the NumPy backend only. The documentation URL points at
  ``docs/`` on GitHub. The JAX-missing errors now say ``pip install jax
  jaxlib``, the Measurement Set instrument-source error names pyuvdata and
  python-casacore instead of ``radiosim[ms]``, and the Measurement Set and
  UVFITS writer dependency errors give ``install_route=pixi-install`` instead
  of ``install_extra=radiosim[ms]`` and ``install_extra=radiosim``. Seven
  Sphinx warnings in sky-loader docstrings and one cross reference are fixed,
  so ``make -C docs clean html`` succeeds again. The README is rewritten and
  shorter: its stale m-mode limits (it listed a nonzero rotation measure as
  refused, which m-mode supports, and left out ordinary-polynomial spectra)
  are corrected, its Jones list now says that the receptor-frame rotation P
  comes from ``receptors.frame`` and the mount type, not from ``jones:``, and
  it states the limits: beta, zenith drift only, no thermal noise, not fast.
  Its commands and examples were run on 2026-12-08.

- **Breaking:** every Rayleigh-Jeans conversion between jansky and kelvin now
  multiplies by one factor rounded once, so the same value converts to the same
  bits at every site. ``rayleigh_jeans_factor`` (Jy per K) and the new
  ``rayleigh_jeans_kelvin_per_jansky`` (K per Jy, with an exact unit scale)
  evaluate ``2 k_B nu^2 Omega / c^2`` and its inverse in exact rational
  arithmetic from the exact SI c and k_B, the float64 frequency and solid angle
  taken as exact, and round once. The sites that use them:
  ``flux_density_to_brightness_temp`` and ``brightness_temp_to_flux_density``
  (and through them ``HealpixData(i_unit="Jy/sr")``, point-source binning,
  bright-source subtraction and the extragalactic loader), the FITS loader, the
  skyh5 loaders (``pyradiosky_file``, ``skyh5_multifile``), HEALPix combination
  and the HEALPix visibility solver. Jy to K is never computed as ``1 /
  rayleigh_jeans_factor`` any more (point binning and HEALPix combination did).
  The Planck formulas are unchanged.

  Sample for all numbers here, unless stated: 1000 frequencies ``10**uniform(7,
  11)`` Hz (``default_rng(105)``), each with its own 192 values, 192000 in all,
  drawn as ``lognormal(0, 4, (1000, 192))`` times ``choice([-1, 1], (1000,
  192))`` from one ``default_rng(1050)``, float64; errors are in ulp of the
  correctly rounded result, against mpmath at 200 bits. Before, Jy/sr to K
  differed between sites, all at 1 sr: ``flux_density_to_brightness_temp``
  differed from the skyh5 conversion in 109734 of 192000 values (at most 4
  ulp), the FITS Q/U/V row in 109307. Against the exact value, Jy to K at 1 sr
  was up to 3.70 ulp off (mean 0.68), Jy to K at an NSIDE-64 pixel up to 4.13
  and K to Jy there up to 3.75 (``brightness_temp_to_flux_density``) and 3.95
  (times ``rayleigh_jeans_factor``). Now 0 of 192000 differ between the sites,
  and the same four are at most 1.44, 1.46, 1.43 and 1.43 ulp off (means 0.34
  to 0.35), within the 1.5 ulp that two roundings allow.

  A unit's scale now enters that factor exactly. Astropy hands a scale over as
  a rounded float (``kJy/sr`` as 1000.0000000000001, ``Jy/deg2`` as
  ``(180/pi)**2`` rounded); the parser rebuilds it from astropy's own unit
  definitions as a rational times a power of pi and falls back to astropy's
  float only when it cannot. Before, the skyh5 conversion took a scale that is
  not a power of ten as exact; worst error over every fifth frequency of the
  sample and its first 50 values, before and after: ``Jy/deg2`` 1.63 and 1.41
  ulp, ``MJy/deg2`` 1.84 and 1.44, ``mJy/arcsec2`` 2.26 and 1.25,
  ``Jy/arcmin2`` 2.70 and 1.45, ``kJy/arcmin2`` 4.51 and 1.32 (mean 2.44 and
  0.36, none of its values correctly rounded before), ``Jy/mas2`` 2.95 and
  1.36, ``0.3 Jy/sr`` 1.66 and 1.33. The FITS loader applies the scale through
  the factor too, for Rayleigh-Jeans rows, so for those rows the scale now acts
  after reprojection instead of before; temperature units and a Planck Stokes-I
  row are still scaled before reprojection. For a prefixed unit this moves a
  pixel where the bilinear interpolation nearly cancels by more than the
  rounding of the factor: one signed 32 x 32 image (``normal(0, 1)``,
  ``default_rng(54)``, NSIDE 32, float64) moved by up to 84 ulp (1.1e-14
  relative) in ``mJy/beam``, 28 to 62 ulp in ``kJy/sr``, ``mJy/sr``,
  ``Jy/deg2`` and ``kJy/arcmin2``, and 2 ulp in ``Jy/sr``; at most 5.3e-16 of
  the map's largest value in every case. A unit whose rebuilt scale disagrees
  with astropy's by more than 4 ulp keeps astropy's value and warns (none of
  the units tried does).

  Converted values change in the last bits: over the sample, Jy/sr to K
  (``flux_density_to_brightness_temp`` at 1 sr) in 109734 of 192000 values by
  at most 4 ulp (5.8e-16 relative), K to Jy at an NSIDE-64 pixel in 114207 by
  at most 4 ulp, the FITS Q/U/V row function at that pixel in 115991 by at most
  5 ulp, a ``kJy/arcmin2`` skyh5 map in 191978 by at most 5 ulp (7.0e-16). A
  map stored in float32 can move by one float32 ulp in a pixel whose kelvin
  value lies that close to a float32 rounding midpoint. The HEALPix visibility
  solver multiplies by the new factor, so its visibilities change in the last
  bits too: five characterization pins of the ``healpix_scalar`` and
  ``healpix_polarized`` workloads moved by at most 4.1e-16 relative, in 12 to
  23 of 48 cube cells with the HEALPix maps of the earlier ``standard`` preset
  and in 12 to 24 with the float64 maps of ``double``, on osx-arm64 under
  Python 3.11 and 3.12, and were re-recorded there; their ``linux-64-py311``
  and ``osx-64-py311`` cells are not re-measured yet. With the float64 maps of
  ``double``, the eight extragalactic HEALPix draw pins (full sky and cone,
  box and union regions, isotropic and clustered) moved too, by at most 2 ulp
  (3.9e-16 relative), and were re-recorded on osx-arm64 under both Pythons;
  rounded to float32 their maps are unchanged. Round trips K to Jy to K are not exact, as before.
  ``flux_density_to_brightness_temp`` and ``brightness_temp_to_flux_density``
  with ``dtype=np.float32`` now multiply the float32 values by the float64
  factor in float64 and round the product once to float32; before, they
  computed in float32. Over 38400 values ``lognormal(0, 4)``
  (``default_rng(3)``) at 150 MHz and 1e-4 sr, Jy to K moved in 18356 values by
  at most 2 float32 ulp and K to Jy in 25003 by at most 4. No caller in
  RadioSim passes ``dtype=np.float32``.

  API changes: ``ParsedBrightnessUnit`` takes ``exact_scale`` (an
  ``ExactScale``, ``rational * pi**pi_power``) and ``scale`` is that value
  rounded once (1000.0 for ``kJy/sr``, ``kJy/beam``, ``PJy/sr`` 1e15 and
  ``W/(m2 Hz sr)`` 1e26, which were one ulp off).
  ``surface_brightness_to_kelvin`` takes an ``ExactScale``, and
  ``healpix_flux_row_to_brightness_temp`` takes one as ``scale``. Both factors,
  and so the Rayleigh-Jeans branches of both converters, raise ``ValueError``
  for a frequency or solid angle that is not finite and positive. Before, the
  arithmetic returned: at a zero frequency or solid angle 0 for K to Jy (and
  for ``rayleigh_jeans_factor``) and ``inf`` for Jy to K; at an infinite
  frequency or solid angle ``inf`` for K to Jy (and for the factor) and 0 for
  Jy to K; ``nan`` for a NaN input; at a negative frequency, including -0 and
  -inf, the same value as at its absolute value; and at a negative solid angle,
  including -0 and -inf, the value with its sign flipped (so -0, -inf or a
  negative number). The Planck branches of the two converters do not check.
  ``HealpixData`` with a ``Jy/sr`` map and such a frequency still reports the
  frequency axis, not the conversion.

  Not changed: pyuvsim does not convert a Jy/sr HEALPix sky to kelvin at all
  (it multiplies by the pixel area and stays in Jy), so no kelvin route
  reproduces its jansky per pixel bit for bit.

- **Breaking:** no frequency is chosen for the caller in the synthetic-source
  and reference-frequency paths left by decision D09, and ``create_test_sources``
  checks its arguments as config validation does (queue row 123). What changes:

  - ``materialize_point_sources_model(lossy=True)`` (and
    ``prepare_sky_model(..., allow_lossy=True)``) with no ``frequency`` and no
    model ``reference_frequency`` refuses a map of several channels, naming
    them; a map of 100, 150 and 200 MHz was read at 100 MHz without a word. A
    map of one channel needs nothing. A ``frequency`` that is not positive and
    finite is refused; ``0`` used to count as not given. The ``Simulator``
    still states its first observation channel under
    ``visibility.allow_lossy_point_materialization``.
  - ``per_source_reference_frequencies`` returns each row's own reference
    frequency and no longer takes ``model_reference_frequency``. It gave the
    model's to every row of a model where no row had one, so in one combined
    sample two flat 0 Hz rows of a 150 MHz model were stored at 150 MHz while
    the flat 0 Hz row of a model with a 120 MHz source kept 0 Hz. Such rows
    are flat (``PointSourceData`` admits no other), so no flux changes. A flat
    sky without a model ``reference_frequency`` can now be re-anchored with
    ``with_reference_frequency`` (it was refused), and ``write_bbs`` gives a
    source without a reference frequency the format line's value
    (``reference_frequency_hz``, else the model's), where it refused one beside
    a source with a reference frequency and wrote the model's frequency over a
    given ``reference_frequency_hz``.
  - ``create_test_sources`` refuses a ``num_sources`` that is not an integer
    of at least 1 and a ``flux_range`` that is not two finite, non-negative
    bounds with ``low <= high``; ``load_test_sources`` refuses
    ``flux_min > flux_max``. Before, in the sample of the fix note:
    ``num_sources=0`` gave an empty sky; ``(10, 1)`` gave a ring with fluxes
    10, 7, 4, 1 Jy and a numpy error in random mode; ``(nan, 1)`` and
    ``(1, inf)`` gave NaN fluxes in a ring; ``(-5, 1)`` gave negative
    fluxes; a third bound was ignored; ``-3``, ``2.5`` and ``True`` sources
    raised numpy errors.
  - ``distribution="random"`` measures each declination in a band that
    crosses the equator from the band edge in its own hemisphere. In a sample
    of 336 bands (36 chosen, 300 drawn; 400 draws each), the largest error in
    degrees against a 60-digit inverse of the band's CDF, in units of the
    double spacing at the band edge of larger modulus, fell from 29 to 3.3 in
    the 214 bands that cross the equator; the draws of the other 122 bands
    are bit-identical and their largest error stays 2.4. Right ascensions and
    fluxes for a seed do not change; no shipped configuration draws a band
    that crosses the equator.
  - ``to_pyradiosky`` loses its 100 MHz fallback for a model without
    reference frequencies. It could not be reached: every point source carries
    its own reference frequency, 0 Hz on a flat row, and that is what is
    written.

- **Breaking:** the phase path is ``float64`` under every precision setting, and
  the precision presets are renamed by content. Before, the ``fast`` preset
  stored source positions in ``float32`` and formed the direction cosines,
  baseline vectors and phase argument in ``float32``. Measured on one 1 Jy source
  at about 58 degrees altitude, east-west baselines from one antenna, 150 MHz,
  one instant, XX phase against an exact phase (astropy geometry in RadioSim's
  pinned Earth-orientation context, phase in mpmath at 60 digits): ``fast`` was
  off by ``3.3e-4``, ``3.1e-3`` and ``3.3e-2`` rad on 1, 10 and 100 km;
  ``float32`` source-position storage alone gave ``2.9e-4``, ``2.9e-3`` and
  ``2.9e-2`` rad, and a ``float32`` compute precision alone ``9.0e-5``,
  ``1.7e-4`` and ``9.5e-3`` rad. Now the baseline vectors, the stored source
  positions and the solver's conversion of them, the direction cosines, the
  phase argument and the phasor (``complex128``) are ``float64`` in code, with
  no key; on the same baselines ``mixed`` (the former ``fast``) is off by at
  most ``2.7e-8`` rad, its ``complex64`` output rounding, and ``double`` (the
  former ``standard``) by at most ``2.2e-12`` rad, the same values as
  ``standard`` before. ``double`` is ``float64`` everywhere: it stores HEALPix
  maps in ``float64`` where ``standard`` stored ``float32``, and an omitted
  ``sky_model.healpix_maps`` now means ``float64``. That doubles map memory:
  12.0 MiB against 6.0 MiB for a 2-channel NSIDE-256 map from the
  ``extragalactic_point_sources`` loader. The presets are ``single`` (new:
  ``float32`` compute, accumulation, output and sky storage, ``float64``
  phase path), ``mixed``,
  ``double`` and ``extended``
  (``float128`` compute, accumulation, output, flux and spectral index,
  ``float64`` HEALPix maps; it replaces both ``precise`` and ``ultra``). The old
  names are rejected in a document (``removed_value``), in
  ``PrecisionInput(preset=...)``, in a ``SimulationOverrides`` value or dict,
  by ``resolve_precision`` and on looking up ``PrecisionConfig.standard`` and
  the other old factories (``AttributeError``), each with the same message
  naming the replacement. ``execution.precision.coordinates``,
  ``execution.precision.jones`` and
  ``execution.precision.sky_model.source_positions`` are rejected as removed
  fields with guidance naming what replaced them, in a document (each at its
  own path, reported together with every other error of the block) and in
  ``PrecisionInput``, ``PrecisionConfig``, ``SkyModelPrecision`` and a
  ``SimulationOverrides`` dict; ``CoordinatePrecision``, ``JonesPrecision``,
  ``ResolvedJonesDtypes.by_term`` and ``PRECISION_FIELD_BY_TERM`` are removed.
  Of the removed ``jones`` fields only ``beam`` was read; the beam is now
  evaluated at the ``default`` precision. That keeps the beam dtype of
  ``fast``, ``standard`` and ``ultra``; ``precise`` evaluated the beam in
  ``float64``, while its replacement ``extended`` evaluates it at ``float128``,
  which an analytic beam evaluates in ``complex256`` where the platform has it
  and a BeamFITS beam refuses. The sum over sources (point solver) and pixels
  (HEALPix solver) now runs at the ``accumulation`` precision on NumPy, JAX
  and Dask: the phase argument and its exponential stay ``float64``, and the
  phasor, the coherencies, Stokes I and the envelope are cast to the
  accumulation dtype before the sum. Before, the ``complex128`` phasor
  promoted the sum to ``complex128`` whatever ``accumulation`` said, and only
  the finished block was rounded. Of the presets this changes only
  ``single``, whose sum is now ``complex64``; it also changes, as intended,
  every custom precision with ``accumulation: float32``. With ``default:
  float64, accumulation: float32, output: float64`` none of 9 cubes (the three
  skies below, on NumPy, JAX and Dask) was identical to before, and the
  largest difference from ``double`` went from ``6.2e-8``..``9.1e-8`` to
  ``8.9e-8``..``1.7e-7`` of the peak. Under ``single``, against the ``double`` run, one 1 Jy point source
  (unpolarized or with Stokes Q) moved by at most ``3.0e-7`` of the peak and
  an NSIDE-16 HEALPix sky by at most ``2.5e-7``; on a 400-source point sky
  and a 300-source NSIDE-16 HEALPix sky (two antennas, 100 and 101 MHz) the
  largest difference from ``double`` went from ``4.1e-7`` to ``8.7e-7`` of the peak (points) and from
  ``5.3e-7`` to ``6.0e-7`` (HEALPix). The ``float32`` sum's error grows with
  the number of terms: on a 20,000-source point sky the review measured
  ``9.4e-7`` of the peak before and ``5.3e-6`` after. ``mixed`` and ``double`` are
  bit-identical to before on NumPy, JAX and Dask for those skies; ``extended``
  was not measured, because the measuring platform has no ``float128``. Provenance records only the remaining keys, so
  ``provenance_sha256`` changes for every run, while ``scientific_sha256`` is
  unchanged for point-source skies under ``double`` (measured on the default
  test run). Thirteen characterization pins built with ``standard()`` HEALPix
  storage moved, each only by the ``float32`` rounding of the maps: in the eight
  map pins (``test_extragalactic_full_sky_pins`` ``healpix_clustered`` and
  ``healpix_isotropic``; ``test_region_draw_pins`` cone, box and union draws of
  both) the old map equals the new ``float64`` map rounded to ``float32``,
  largest relative change ``5.9e-8``, pixel indices unchanged; in the five
  tier-6 HEALPix visibility cubes (scalar and polarized workloads under the
  section 13.4, exact-taper production and polarized-transport pins) the
  largest change is ``1.4e-7`` Jy, ``3.0e-8`` of the cube's peak. Their
  osx-arm64 py311 and py312 cells were re-measured in two fresh processes each.
  Their linux-64 and osx-64 cells were not re-measured and keep their former
  values, so those five pins will fail on linux-64 (the CI platform) and
  osx-64 until someone measures them there. No pin runs the former
  ``fast`` preset, and no m-mode pin moved. The
  m-mode solver's phase-manifest literal still reads ``"standard"``
  (``core/mmode/solver.py``, governed). See ``docs/migration_guide.md``.

- A VizieR or RACS load with a ``region`` asks the server for an area that
  contains the region, and RadioSim's exact trim alone decides which rows are
  inside (D30 item 1, queue row 80). Before, a VizieR box load sent VizieR's
  own box (``-c.bd``), whose shape is not RadioSim's coordinate box, and lost
  rows the box holds; a RACS load sent ADQL ``BOX`` and ``CIRCLE`` and so
  depended on how CASDA defines them.

  * **VizieR.** Each cone or box of the region is sent as one cone
    (``-c.rd``): a cone with its radius plus one arcminute, a box with the
    largest great-circle distance from its centre to a point of the box plus
    one arcminute (``radiosim.core.sky.support.server_region``).
  * **RACS.** Each cone or box is sent as ``BETWEEN`` ranges of declination
    and right ascension on the columns the loader trims on, plus one
    arcminute; a region crossing right ascension 0 becomes two right-ascension
    ranges, a cone reaching a pole has no right-ascension range, and no ADQL
    geometry is sent.
  * **Measured before.** NVSS at or above 3 mJy on CfA (2026-12-02 and -03),
    rows a box holds (a cone half a degree larger trimmed to the box by an
    independent haversine and coordinate test) against rows loaded: 20 x 4 deg
    at (150, +30) deg, 2,918 of 3,017; 20 x 2 deg at (45, +70), 534 of 563; 16 x
    2 deg at (0, +50), crossing right ascension 0, 763 of 793; 40 x 2 deg at (0,
    +84), 323 of 335; 20 x 2 deg at (200, -20), 1,431 of 1,504. All 243 lost
    rows lay nearer the box edge farther from the equator, up to 1,232 arcsec
    from it. Five other boxes (2 to 6 deg of right ascension, and one of 20 deg
    at declination +87) and three 1 deg cones (one crossing right ascension 0,
    one holding the north pole) lost none. MALS DR1 row 1333597 (queue item 41)
    was lost from a 2 x 2 deg box whose southern edge lay 2, 5 or 10 arcsec
    south of it, the row 0.95 deg of right ascension from the centre, and loaded
    at 20 arcsec.
  * **Measured after.** The same thirteen NVSS regions load every row the oracle
    finds (0 lost, 0 extra), and row 1333597 loads in all four boxes. RACS:
    the loader's queries were run against an existing CASDA table
    (``AS110.racs_mid_components_v01``, because none of the registry's three
    RACS tables, such as ``casda.racs_dr1_sources_v2021_08_v01``, was known to
    CASDA on 2026-12-02, which this change does not address), nine regions (six
    boxes, three cones; five crossing right ascension 0, one holding the south
    pole): 0 rows lost before and after. A tenth, a 50 x 2 deg box at (0,
    -89.5) deg reaching the south pole, lost 4 of its 29 rows at or above 10
    mJy before, through ADQL ``BOX``, and 0 after (2026-12-03; the review of
    this change found 1 lost row in the same box).
  * **Not a region effect.** The other row of item 41, MALS DR1 866851, loads
    in neither version: it lies 10.81 arcsec from row 1009221 of a pointing
    whose centre is nearer (SepPtg 49.94 against 56.28 arcmin), an ``M``
    source with ``MajFWHM`` 24.38 arcsec, so the repeat-detection rule's match
    radius of half that (12.19 arcsec) keeps 1009221 alone.
  * **MALS at a region edge: unchanged.** The MALS loaders trim the rows to
    the region before choosing one detection of a source, so the rows the
    server returns outside the region reach no MALS decision, and a
    detection inside a region's edge can still load alone where the group's
    other detection lies outside (the user guide's whole-table counts, 169 DR1
    and 73 DR2 rows, still hold).
  * **Cost.** The server's area is larger than the region (about 1.57 times
    for a small square box, up to the whole sky for a box spanning every right
    ascension), so a box load downloads more rows than it keeps, and
    ``max_rows``, a limit per query, counts rows of that area outside the
    region.

- **Breaking:** bright-source subtraction fits overlapping candidates together,
  and in automatic detection measures the flux each source leaves instead of
  inferring it from the fit (queue row 121, the parts fix 40 left). What
  changes:

  - Candidates whose fitting patches share a pixel, directly or through a chain
    of others, are fitted in one least-squares solve, each with its own Gaussian
    and planar baseline on its own patch (a pixel's background is the baseline
    of the candidate whose centre pixel is nearest), with an analytic sparse
    Jacobian. Fitted one at a time, each fit held part of its neighbour. Sample:
    100 and 60 Jy sources of FWHM 1.5 pixels at RA 20 deg, Dec 10 deg and 1 to 8
    pixels east, NSIDE 32, 10 Jy limit, ``precise``, flux left read as the map's
    sum less the 5 K background. On ``main`` (``4b404ac``), with the catalogue
    and inpainting off, 1 to 2 pixels apart 155.3 to 177.8 Jy too much was
    removed and 3 pixels apart 74.9 Jy was left; in detection, 4 pixels apart,
    the map was ``ABOVE_THRESHOLD`` with 34.80 Jy left. Now 0.03 to 0.07 Jy is
    left at every separation from 1 to 8 pixels with the catalogue (each fill
    method and inpainting off) and from 3 to 8 pixels in detection, all
    ``ABOVE_THRESHOLD``; at 1 to 2 pixels detection finds one candidate, as
    before. Two catalogue sources less than half a pixel apart can exhaust the
    solve's 2000 evaluations per candidate and are then ``fit_failed``. A
    candidate alone is fitted as before: 576 maps of isolated sources (NSIDE 16
    and 32, FWHM 1.5 to 6 pixels, 30 and 300 Jy, three positions, both presets,
    all three fill settings, detection and catalogue) are bit-identical. The
    solve costs time where candidates chain. Automatic detection on the
    408 MHz Haslam map at a 30 Jy limit took 36 s against 23 s at NSIDE 32
    (largest group 107 candidates) and 323 s against 109 s at NSIDE 64 (one
    group of 1177 candidates along the Galactic plane took 318 s); NSIDE 128,
    where that map gives a group of 4528 at a 10 Jy limit, was not timed.
  - In automatic detection the report measures what each subtracted source
    left on the finished map: the map less a local background, summed over the
    pixels within the fitted centre's offset plus ``flux_left_radius_sigma``
    fitted major-axis sigmas and over the fitting patch. The background is the
    thin-plate spline through the known pixels within 3 neighbour steps of that
    disc (the ``minimum_curvature`` surface), so a uniform background or a
    uniform slope on the disc's tangent plane is removed to rounding (a 7.25 Jy
    residual on such a background, on a disc of 103 pixels at NSIDE 32, came
    back within 2.6e-13 Jy of its own pixel sum for slopes up to 50 Jy per
    radian). ``flux_left_radius_sigma`` is required in
    detection, with no default, rejected with a catalogue, and recorded in the
    report (``SourceSubtractionReport.flux_left_radius_sigma``, a required
    field). Before, the report took the fitted Gaussian's flux outside the patch
    plus what inpainting put back, and the fit's planar baseline absorbed part
    of the source. Sample: one source on a 5 K background at six positions (RA
    20, 80, 140, 200, 225.03 and 279.25 deg, Dec 10, -20, 30, -5, 39.46 and
    -26.08 deg; the last two drawn with ``numpy.random.default_rng(7)``), 14
    fluxes from 15 to 3000 Jy (12 spaced evenly in log, plus 53.35 and 94.87
    Jy), FWHM 1.5 to 5 pixels in steps of 0.5, 10 Jy limit, ``precise``, radius
    5, 672 maps per cell. Maps counted removed with 10 Jy or more left, on
    ``main`` and now:

    =======  ======================  =====================  ===========
    NSIDE    ``fitted_background``   ``minimum_curvature``  now (both)
    =======  ======================  =====================  ===========
    16       68 (up to 33.60 Jy)     25 (up to 32.24 Jy)    0
    32       18 (up to 15.20 Jy)     8 (up to 13.50 Jy)     0
    64       2 (up to 10.48 Jy)      2 (up to 10.47 Jy)     0
    =======  ======================  =====================  ===========

    No map of that sample with less than 10 Jy left is ``INCOMPLETE`` now. On a
    background with a 3 K dipole added (axis (0.3, -0.5, 0.81), NSIDE 32), which
    is not planar across the disc, 2 maps per method are still counted removed
    with 10.13 and 10.46 Jy left (``main``: 20 and 8, up to 15.07 Jy), and 3 and
    2 maps with 9.72 to 9.93 Jy left are ``INCOMPLETE``. The measurement is only
    as good as the local background. On the Haslam map with no source at all
    (40 positions per cell, ``default_rng(3)``, radius 5, Jy at 408 MHz), the
    median of what it read for fits of FWHM 1.5, 3 and 5 pixels was 3.2, 8.3
    and 26 Jy at NSIDE 128 above 30 deg of Galactic latitude, 17, 54 and 171 Jy
    at NSIDE 64, and 100 to 1276 Jy at NSIDE 32; within 5 deg of the plane, 12
    to 675 Jy at NSIDE 128 and 55 to 2678 Jy at NSIDE 64. On such maps most
    detected sources are listed as not removed. The median was larger at radius
    6 than at 5 in 26 of those 27 cells, and on the dipole sample the largest
    error was 4.85 Jy at radius 6 against 1.93 Jy at 5; radius 4 cut off up to
    0.8 Jy of a 3000 Jy source's residual on the flat background.
  - A detected fit that ends on its width bound is judged by the same
    measurement. It used to be ``width_at_bound`` and never counted removed: a
    15 Jy source of FWHM 5.5 pixels at NSIDE 16 and 32 (two positions) left
    5.97 to 6.50 Jy and was ``INCOMPLETE``; it is now counted removed. With
    ``flux_limit_jy`` or more left the reason is still ``width_at_bound``.
  - New unremoved reason ``unmeasured``: the measuring disc would reach beyond
    60 deg of the source (at NSIDE 4, five sigmas of a fit on the width bound
    are about 156 deg), or the known pixels around it do not span a plane.
  - The disjointness check's rule for a ``per_channel`` map (rule 2.2b) also
    reads where the catalogue's completeness starts: a catalogue complete only
    from 500 Jy (or 11 Jy) was accepted beside a map subtracted per channel at
    10 Jy, leaving 10 to 500 Jy in neither layer; it is refused now, as before
    when the completeness ends below the highest scaled threshold.
  - ``realistic_foreground_sky`` read a ``per_channel`` template's threshold as
    a cut at one frequency. With a template subtracted per channel at 10 Jy
    (150 MHz) and a catalogue at 150 MHz it refused a 5 Jy floor, which the
    combine's per-channel cut makes safe, and accepted a 50 Jy floor, which
    leaves 10 to 50 Jy in neither layer. It now requires the floor to be at
    most the lowest per-channel threshold scaled from the recipe's channels to
    the catalogue's frequency. Templates subtracted under ``reference``, every
    registered one, are checked as before.
  - Not changed (decision D19's documented limit): the detection gate reads the
    fit, so a source wider than the fit's width cap is counted below the
    threshold and left whole. Re-measured at RA 20 deg, Dec 10 deg and RA 80
    deg, Dec -20 deg, NSIDE 16 and 32, ``fitted_background``: from FWHM 6
    pixels for 15 Jy and 8 for 30 Jy at both positions, and for 100 Jy from 10
    at one position and 12 at both, as the review measured. A source alone is
    fitted as before, so this fix does not move that limit.
  - Also in row 121, already fixed by fix 40 (``068812a``): a ``reference``
    and a ``per_channel`` map combined with one catalogue raise.

- **Breaking:** just above the horizon the troposphere's mapping functions
  and ``T`` give a finite value wherever float64 can hold it. Where it cannot,
  they raise ``OverflowError`` naming the function, the elevation and the part
  of the mapping that diverges, instead of returning ``inf``; the exception is
  ``T`` with an opacity factor that rounds to ``0``, which returns ``0``. Below
  ``sin(el)`` of 1/1.8e308, about 5.6e-309 rad, ``1 / sin(el)`` is not
  representable. What changes (45 deg N, day 28, unless stated):

  - ``niell_mapping_function`` (hydrostatic) formed its height correction as
    ``(1 / sin(el) - f_ht) H_km`` and returned ``inf`` where only
    ``1 / sin(el)`` overflowed. At 1 m and 1e-309 rad it now returns
    9.999999999999981e305. Four cases (1e-309 and 1e-310 rad at 1 m, 1e-310
    rad at -1 m, 2e-309 rad at 100 m) lie within 0.23 eps of a 40-digit
    ``mpmath`` evaluation of Niell's printed coefficients.
  - Where the value itself passes 1.8e308, ``simple_mapping_function`` (below
    5.563e-309 rad) and the hydrostatic function with a height correction (at
    1073 m, below about 5.97e-309 rad) raise ``OverflowError``. Without a
    height correction, and for the wet component, the continued fraction
    stays finite down to the horizon: 37.357 and 57.139 at 1e-310 rad.
  - ``TroposphereJones.compute_jones_batch`` used to raise
    ``JonesEvaluationError``, calling the ``nan`` from ``inf`` a defect in the
    term, at 1e-310 rad and 150 MHz in every combination tried: ``niell`` at a
    1073 m site and ``simple``, each with and without a zenith opacity of 0.1,
    and with zero zenith delays. Its outcome now depends on whether the delay
    phase ``2 pi nu tau`` is a finite float64:

    - Where the phase is finite, it returns the matrix. At 1e-310 rad that
      holds for ``niell`` with no hydrostatic delay (the wet mapping stays at
      57.139) and for ``niell`` at a 1 m site (a phase of 7.2e307 rad). It
      also holds for ``niell`` at a sea-level site, which returned the same
      value before.
    - Where the phase is not finite and the opacity factor rounds to ``0`` (a
      zenith opacity of 0.1 at 1e-310 rad, a factor below 2**-1075), it
      returns exactly ``0``. That is the correctly rounded matrix, whatever the
      phase.
    - Where the phase is not finite and the factor is not ``0``, it raises
      ``OverflowError`` naming the delay phase. At 1e-310 rad and 150 MHz with
      no opacity that happens for ``simple``, also with only a 0.1 m wet delay,
      and for ``niell`` at 1073 m: the phase there is beyond 1e310.

    A ``frequency_hz`` of ``inf`` or ``nan`` now raises ``ValueError`` instead
    of being reported as an overflow at the horizon.
  - ``TroposphereJones.delay_s`` returns the delay wherever it is
    representable: 8.0055e301 s at 1e-310 rad for ``simple`` with 2.4 m of
    zenith delay, against ``inf`` before. It raises ``OverflowError`` once the
    delay itself passes 1.8e308 s, below about 4.3e-317 rad for a 2.3 m zenith
    delay. ``opacity_attenuation`` forms its exponent as
    ``(tau_0 / 2) / sin(el)`` where the airmass overflows, so a zenith opacity
    of 1e-320 at 1e-310 rad gives ``exp(-5e-11)`` instead of ``0``.
  - Elevations between 90 and 180 deg remain accepted, as a direction past the
    zenith, ``180 deg - el`` above the horizon on the opposite azimuth (an
    over-the-top mount). Both mapping functions and the opacity depend on the
    elevation only through ``sin(el)``. A new test holds them to the 40-digit
    evaluation from just past ``pi / 2`` to one double below ``pi``.

  Eight ``Simulator`` runs gave cubes and ``scientific_sha256``
  bit-identical to the parent: seven point-source runs of 3000 sources over
  12 h (``niell`` and ``simple``, opacity-only runs, a site at -430 m) and one
  NSIDE-16 HEALPix run. Their horizon mask keeps only altitudes above zero,
  and the lowest altitude that reached ``T`` in them was 1.12e-5 deg, far
  above 5.6e-309 rad. A further 4,050,194 values are bit-identical:
  mapping functions, delays, attenuation and ``T`` from 1e-300 rad to 179.99
  deg, and mapping functions at 5.6e-309 to 2.3e-308 rad for heights where the
  parent was finite.

- The Q/U transport angle and the Gaussian axes now reach machine precision
  next to the Sun, and the transport angle and the operational hour angle
  and declination (``equatorial_from_horizontal``, also read by
  ``DirectionBatch``, the parallactic-angle term and beam squint) next to a
  celestial pole, at any site latitude from -90 to 90 deg. The angle is
  measured in the operational basis at Astropy's float64 alt/az; against the
  basis at the exact apparent direction it stays limited by the rounding of
  that direction, about 1e-16 over its distance from the observer's
  celestial pole. Next to the Sun the deflection strength divides by ``1 +
  p.e``, about 1e-6 there, and the code formed it as ``|p + e|**2 / 2``,
  which assumes a unit Sun vector; ERFA's is unit only to about 1e-16. It
  now adds ``1 - |e|**2``, formed exactly once per time. Against a 60-digit
  reference that takes ERFA's vector as ERFA holds it, 7 directions at each
  separation, 2 sites x 2 epochs, the largest angle error falls from 3.6e-12
  to 5.4e-15 rad at 0.0811 deg from the Sun's centre and from 1.9e-14 to
  3.3e-16 rad at 0.3 deg, and the largest axis-component error from 4.7e-12
  to 2.4e-15 and from 2.5e-14 to 3.7e-16. Far from the Sun the added term
  moves only last bits: on 20,000 random directions x 3 sites x 2 epochs,
  beyond 5 deg from the Sun, 7 axis rows change, by at most 1.1e-16. Next to
  a celestial pole ``cos(lat) sin(alt) - sin(lat) cos(alt) cos(az)`` cancels
  and the arcsine of ``sin(dec)`` loses precision, both by about 1e-16 /
  cos(dec). Where cos(dec) < 1/2 the hour angle now comes from ``sin(alt -+
  lat) +- 2 sin(lat) cos(alt) {sin, cos}^2(az / 2)``, with the sign of
  ``sin(dec)``, whose difference ``alt -+ lat`` is exact next to that pole
  whatever the azimuth, and the declination from an arctangent. Where
  cos(dec) >= 1/2 hour angle and declination keep their earlier bits (all of
  1,732,776 random directions over 10 latitudes from -90 to 90 deg). Against
  50-digit trigonometry on the same float64 inputs, 384 directions from 1e-8
  to 0.5 rad of both celestial poles at each of 11 latitudes (-90, -89.99,
  -85, -30.7, 0, 52.9, 78.2, 85, 89.9, 89.99, 90 deg), the largest
  hour-angle error falls from up to 8.1e-9 rad (4.6e-12 at +-89.99 deg;
  3e-16 at 0 and +-90 deg, where the earlier form did not cancel) to at most
  5.0e-16 rad, and the largest declination error from 1.0e-8 to 1.1e-8 rad
  at every latitude to at most 3.2e-16 rad. The transport angle of a source
  at the ICRS or FK5 pole (8 longitudes, both poles, 2 sites x 2 epochs)
  falls from 4.6e-14 to 4.3e-16 rad; at colatitudes 1e-3, 3e-3 and 1e-2 rad
  it was up to 1.35e-13 rad and is now at most 4.8e-16 rad. At sites at
  latitude 90, -90 and 89.99 deg (8 longitudes at colatitudes 0 to 0.1 rad
  of the visible pole, 2 epochs) it is at most 5.2e-16 rad. A ``Time`` array
  of length one is now taken as its one time by ``tangent_basis_angle`` and
  ``icrs_tangent_axes_enu`` (one coordinate then gives a scalar angle); more
  than one time, or more than one location, is refused.
  ``equatorial_from_horizontal`` broadcasts altitude and azimuth against
  each other. No characterization pin moves.
  ``docs/user_guide/jones_terms.rst`` no longer describes the earlier finite
  differences.
- **Breaking:** synthetic sources, and every other point source, now have a
  stated reference frequency or a flat spectrum, and random test-source
  declinations keep their resolution at a pole. What changes:

  - ``PointSourceData`` refuses a row with a nonzero spectral index or spectral
    coefficient, or a nonzero rotation measure on a row with a nonzero Stokes Q
    or U (at the reference or in a sampled spectrum), and no positive, finite
    ``ref_freq``, so ``create_from_arrays``, ``create_test_sources`` and the
    loaders do too. A rotation measure on a row whose Q and U are 0 at every
    frequency rotates nothing: that row needs no reference frequency and keeps
    its rotation measure as stored (decision D09 item 1, as the owner
    accepted it). DP3 loads such a BBS row when its polarization is a
    ``PolarizedFraction`` of 0 or ``Q = U = 0`` at a ``ReferenceWavelength``,
    and refuses ``Q = U = 0`` with neither a reference frequency nor a
    wavelength; RadioSim loads all three. Such
    a source used to be kept with ``ref_freq`` 0 and had no single spectrum: a
    ``test_sources`` entry with ``spectral_index: -2`` had the same flux at 100
    and 200 MHz in point form, and a 200/100 MHz kelvin ratio of 0.0625 in
    HEALPix form (0.25 is a flat source), and with a second sky entry the first
    observing channel became its reference. A rotation measure of a polarized
    source without a reference was ignored in a one-entry ``rime`` sky. In 96
    generated ``pyradiosky_file`` loads ('full', 'subband', 'spectral_index' and
    'flat' files, some rows at 0 Hz; four ``reference_frequency_hz`` choices) 95
    loaded before, 32 of them with a slope and no reference; 63 load now, none of
    them so, and the 32 are refused naming their rows. The same 24 files through
    ``skyh5_multifile`` load 8 times before and now, never with a slope: that
    loader takes only single-channel 'full' and 'subband' files. BBS rows with a
    ``SpectralIndex``, or a ``RotationMeasure`` with a nonzero Q or U, and no
    reference frequency are refused with the file and line, also in the numeric
    layout of a file without a format line, whose seventh column is the
    reference frequency. A BBS row with neither an index nor a
    reference frequency loads flat; it was stored with an index of -0.7 that
    nothing applied in a one-entry ``rime`` sky.
  - No observing channel stands in for a missing reference frequency in the
    point and HEALPix combination, HEALPix materialization, the
    ``test_sources`` HEALPix form, ``Simulator`` setup or
    ``realistic_foreground``, whose bright catalogue must now state the
    frequency of its fluxes. The first channel is still the reference of a
    lossy HEALPix-to-point conversion
    (``visibility.allow_lossy_point_materialization``), where it is the channel
    the fluxes are read from. For a common ``spectral_index`` of -0.7 and a
    reference of 137 MHz, on no channel, each visibility of a 20-source ring on
    three baselines equals the flat sky's times ``(nu / nu0) ** -0.7`` to 1e-12
    relative, with and without a second entry that never rises and for a band
    starting at 100 or at 150 MHz.
  - ``test_sources`` takes ``reference_frequency_hz``, in a configuration (which
    requires it with a nonzero ``spectral_index``) and in ``load_test_sources``,
    where it replaces ``reference_frequency``. The default spectral index of
    ``test_sources``, ``create_test_sources`` and ``create_from_arrays`` is 0
    instead of -0.7.
  - The sky of the ``radiosim init`` template is flat (it stated a
    ``spectral_index`` of -0.7, which a ``rime`` run did not apply), and so is
    the default sky of ``radiosim simulate``. There is no option to use a
    channel as the reference frequency.
  - ``flux_min`` or ``flux_max`` alone is refused by ``load_test_sources`` and by
    config validation. It was ignored: ``flux_min=20`` gave fluxes of 1 to 10
    Jy. ``realistic_foreground`` gives its flux floor as ``flux_min``, so
    ``bright_catalogs: test_sources`` needs ``flux_max`` in
    ``bright_catalog_kwargs``.
  - ``distribution: random`` measures each declination from the band edge nearer
    a pole instead of through ``arcsin``. Bands of half-width 1e-6 deg: 2
    distinct declinations in 100,000 draws at either pole before, more than
    99,000 now; 549 in 1,000,000 at 89.9999 deg before, more than 99,000 in
    100,000 now. Against a 60-digit inverse of the band's CDF, in one sample
    (400 draws per band, 22 bands from zero width to the full sky), the largest
    error in degrees is 7.3 times the spacing of doubles at the band edge (band
    [-90, 89]; at most 2.7 in the other bands of that sample); it was 5e7 for a
    1e-6 deg cap and 404 for [89, 90]. The review's sample of 336 bands gave at
    most 8.9 (band [-89, 90]); wide bands that cross the equator lose a few
    spacings against the earlier form. Right ascensions, fluxes and Stokes columns for a seed are
    bit-identical in the 180 random skies compared (3 seeds, up to 100,000
    sources, 10 bands, standard and fast precision). Their declinations at
    standard precision moved by at most 4e-14 deg for the full sky and the bands
    that stay 10 deg or more from a pole, 1.2e-12 deg in [-90, -60] (2.6e-12 deg
    in the review's sample), 1.5e-11 deg
    in [84, 90], 3.6e-9 deg in a 2e-6 deg band at 89.9999 deg and 7.1e-7 deg in
    the 1e-6 deg cap.
  - ``create_test_sources`` refuses a ``reference_frequency`` that is not
    positive and finite; it was accepted.
  - ``create_test_sources`` refuses a non-finite ``dec_deg`` (a NaN gave a
    full-sky random band, or NaN positions in a ring), a ring outside
    [-90, 90] deg, and, in random mode, a non-finite or negative
    ``dec_range_deg`` (-1e-20 was accepted at 30 deg). ``dec_deg`` and
    ``dec_range_deg`` of -0.0 give a ring at the equator; numpy rejected them.
    The debug log names the seed used. The default provenance still declares
    full-sky coverage for any band, now documented: the sources are the whole
    synthetic sky.

  Pins: ``configs/config.yaml`` draws a random sky, and its eight osx-arm64
  cells (production and pre-exact-taper ablation; scientific fingerprint and raw
  cube; Python 3.11 and 3.12) are re-measured. No visibility moved by more than
  6.6e-16 of the largest one, and with the earlier declination step restored all
  eight earlier values reproduce. ``configs/receptor_circular_example.yaml``,
  also random, did not move. The tables held no cell of another platform.

- A ``casa_loc`` layout whose coordinate line is written as CASA writes it,
  ``# coordsys=LOC (local tangent plane)``, now loads. The loader read only
  ``#coordsys=`` with no blank and required the value to be exactly ``LOC`` or
  ``ENU``. That refused ``antenna_layout_examples/example_casa_loc.cfg`` and
  all 149 of the 241 ``.cfg`` files shipped with casadata (CASA 6.7.6,
  ``alma/simmos``) that state a ``LOC`` frame; CASA's own ``simutil`` reads the frame from the first
  letters of the value. The loader now reads ``#``, ``coordsys`` and ``=``
  with or without blanks and takes the first word of the value. Measured: the
  example loads (10 antennas), and 143 of those 149 files load; the other 6
  (ALMA ``aca.cycle*.named.cfg``) are still refused because their rows carry
  more than six fields. The 92 files stating an ``XYZ`` or ``UTM`` frame are
  refused as before, now with the frame named.
- **Breaking:** under ``execution.simulator: mmode``, ``Simulator.run()`` now
  refuses ``beams.aperture_physics`` with support legs or a Zernike surface,
  with ``UnsupportedConfigError`` issue ``mmode_aperture_physics`` on
  ``beams.aperture_physics``, before any solver computation, and
  ``radiosim validate`` reports it from the document. No test checks the
  m-mode solver against such a beam, and the m-mode solver ran one with no
  message: on the compact m-mode fixture of the new test
  (``_compact_mapping`` in ``tests/unit/test_simulator/test_mmode_aperture_stopgap.py``:
  one 5.5 Jy ``test_sources`` source, seed 1, at declination -75 deg, 4 m
  east-west baseline, 2.5 m uniform pupils, 50 to 52 MHz, ``lmax`` 16),
  measured on the parent ``2e1baec``, a coma surface (``n`` 3, ``m`` 1,
  0.3 m) ran to a cube that differs from the unaberrated disk's by up to
  0.645 Jy (coma cube peak 1.55 Jy). This corrects the figure in the message
  of commit ``b54e78c`` (0.586 Jy on a 1.41 Jy peak), which came from a
  separate 5.0 Jy source rather than the fixture's 5.5 Jy one; the fractions
  are unchanged. Measured on single beams at 50 MHz on the same
  pupil, four 0.1 m legs and every one of the modes ``(2, 2)``, ``(3, 1)``
  and ``(3, 3)`` made the beam depend on azimuth, and the modes ``(2, 0)``,
  ``(4, 0)`` and ``(2, 2)`` made it complex. A blockage with a central shadow
  and no legs still runs: its beam matches the closed-form annular pupil
  ``2 J1(x)/x - eps^2 2 J1(eps x)/(eps x)`` to ``1.0e-15`` (``eps`` 0.2, 1080
  directions, 50 and 52 MHz), and on the same fixture its m-mode cube differs
  from the same run fed that closed form by at most ``4.0e-15`` Jy, ``2.0e-15``
  of the 1.98 Jy peak, against ``6.1e-16`` of the 2.17 Jy peak for the
  unblocked disk and its Airy beam. The hint names the affected
  antennas (the first five, then a count) and the refused legs and modes. The
  refusal joins any ``mmode_public_*`` issue in one error. It is a stopgap
  until the governed m-mode change lifts it with a test: it lives in
  ``MModeSimulator.solve()`` and in the ``validate`` rule set, so a direct
  ``solve_mmode()`` call bypasses it, and no governed m-mode file changed, so no
  m-mode ``scientific_sha256`` moved. ``MMODE_ISSUE_MESSAGES`` now also holds
  ``mmode_point_morphology_malformed`` and ``mmode_aperture_physics``, and two
  guide sentences from the Gaussian-source stopgap are corrected (which
  function ``solve()`` calls, and that a malformed shape needs correcting rather
  than ``rime``). See ``docs/migration_guide.md``.

- An ``aperture_physics`` beam evaluated at many directions in one call no
  longer stops at the fixed ``2**28`` phase-evaluation cap when the same
  directions in smaller calls run. The cap bounds one solve of an internal
  batch (at most 256 directions); a batch over it is now solved as its two
  halves, each exactly as a call with that half alone would solve it, and
  only a single direction over the cap is still refused. Measured on the case
  that failed (``Z_2^2`` of 0.1 m on a 14 m uniform dish at 150 MHz, 260
  directions at altitude 30 to 90 deg and azimuth every 18 deg): the solve of
  the first 256 directions stopped at 268,468,992 phase evaluations; one of
  128 needs 166,201,728. The call now runs and equals separate calls on
  directions 0:128, 128:256 and 256:260 bit for bit. It is not bit-identical
  to calls of 36 directions, which group the directions differently: the
  quadrature orders and the convergence test are set per batch, and the two
  agree to ``5.8e-16`` (largest ``|e|`` ``0.82``), with 36 of the 260 values
  equal bit for bit. A call
  whose batches stay under the cap takes the same path as before. The Ruze
  diagnostic solves its directions in one solve and keeps its own caps.

- **Breaking:** skyh5 frames, Stokes rows, point sets and logarithmic units.
  These inputs loaded and are now refused with a ``ValueError`` that names the
  file (see the migration guide):

  - A HEALPix skyh5 file that states no frame (no ``Header/hpx_frame`` and no
    ``Header/frame``) is refused by ``pyradiosky_file`` and ``skyh5_multifile``,
    naming the missing entries. Both read it as ICRS with a warning.
  - A HEALPix frame name not in lower case (``ICRS``, ``Icrs``, ``GALACTIC``,
    ``Galactic``), in any of the three places a file can state it, is refused by
    both loaders. ``skyh5_multifile`` loaded it and ``pyradiosky_file`` refused
    it through pyradiosky; the rule is now pyradiosky's and astropy's, which know
    only ``icrs`` and ``galactic``.
  - ``skyh5_multifile`` refuses a HEALPix ``Data/stokes`` with one, two or three
    Stokes rows, which pyradiosky cannot read and ``pyradiosky_file`` already
    refused.
  - The files of a ``skyh5_multifile`` point set counted as one source list when
    ``np.allclose`` with ``atol=1e-9`` and its default ``rtol=1e-5`` accepted
    their longitudes and latitudes: near right ascension 360 deg a source could
    move 12 arcsec between files (13 arcsec was refused), and 2.5 arcsec in
    declination near declination 80 deg. A source may now move by at most 1e-9
    rad on the sky, measured as a great-circle angle, at every position and
    across right ascension 0. The error gives the largest move.
  - ``parse_brightness_unit`` refuses a logarithmic unit (``dex(K)``,
    ``mag(K)``, ``dB(K)``, ``dex(Jy/sr)``). It returned the factor astropy
    gives for one unit (10 for ``dex(K)``), so a FITS image with
    ``BUNIT = 'dex(K)'`` and a stored 2.0 loaded as 20 K, and ``mag(K)`` as
    0.796 K (measured with ``load_fits_image``). The skyh5 loaders already
    refused these units. A structured unit (``(K, mK)``) was already refused and
    is now refused with the same message.

- Kelvin values of skyh5 HEALPix files stored in a temperature with an SI
  prefix, every one from ``qK`` (10^-30) to ``QK`` (10^30), are now the stored
  value times the exact prefix, rounded once to float64, in
  ``pyradiosky_file``, ``skyh5_multifile`` and ``load_skyh5``. Positive powers
  of ten up to 10^22 are exact float64 values, so a prefix up to 10^±22 is
  applied in NumPy by multiplying or dividing by an exact number (``mK``
  divides by ``1000.0``; ``0.001`` is not exact). For ``q``, ``r``, ``y``,
  ``Y``, ``R`` and ``Q`` (10^±24 to 10^±30) no float64 holds the power of ten,
  so each value is computed in exact integer arithmetic, about 0.7 µs per value
  (10^6 values, one machine). The loaders multiplied by the float ``0.001``:
  over 768 values of one NSIDE-4 file in mK (``lognormal(0, 3)`` with Q, U and
  V given random signs, drawn from ``numpy.random.default_rng(117)``), 95
  float64-stored values were 1 ulp from the correctly rounded value, and 111
  float32-stored values drawn next from the same generator (103 from a fresh
  ``default_rng(117)``); none are now. Over 5,008 signed values across the
  float64 range, every prefix from ``qK`` to ``QK`` gives the correctly rounded
  product, subnormal results, infinities and the sign of zero included. In the
  valid-file corpus of 1,942 loads, 188 of the 288 loads of mK and uK files
  change: those with float64 maps (the ``precise`` preset), in the maps, Q, U
  and V only, by at most 1 ulp. The 100 with float32 maps (``standard`` and
  ``fast``) and the other 1,654 loads are identical in every field. A prefix
  that is not a power of ten (``0.3 K``) is multiplied as before (row 104).

- Building or replacing a ``HealpixData`` with a full-length ``hpx_inds`` no
  longer sorts it to look for a duplicate pixel. Measured with one float32
  channel, natural and permuted order, on one machine under load (load average
  about 190): at NSIDE 1024, build 2.7 s and 6.8 s and ``replace`` 1.7 s and
  5.4 s before, 0.96 s and 0.05 s and 0.24 s and 0.06 s now; at NSIDE 4096,
  build 49 s and 136 s before, 1.2 s and 1.3 s now, and peak memory 9.2 GB
  before, 3.5 GB now. A duplicate is still refused with the same message;
  over 288 test arrays the new check and ``np.unique`` agree. A ``HealpixData``
  unpickled from a pickle written before ``is_sparse`` was stored (fix 32's
  commits ``8c09e0f`` and ``baead7b``) raised ``KeyError: '_is_sparse'``; its
  answer is now worked out when it is unpickled.

- An antenna name holding NUL is refused when the instrument is resolved,
  naming the antenna, before any run and whatever the output. HDF5,
  Measurement Set and summary JSON refused it only after the solver had run,
  and UVFITS had a rule of its own; that UVFITS rule is removed. Measured with
  ``radiosim simulate`` on a two-antenna layout: all four formats now stop
  before the solver is entered. This is a breaking change for a run that wrote
  nothing, which used to accept such a name.
- A UVFITS export no longer fails after the run on a character outside
  printable ASCII in a HISTORY line, which a FITS header card cannot hold. The
  projection record carried such characters raw, for example a non-ASCII
  letter in the antenna layout's path or DEL in an antenna name (an 8-character
  ASCII name may hold DEL). In the record, which is JSON, they are now
  written as ``\uXXXX`` escapes (a character above U+FFFF as its surrogate
  pair), which decode to the same strings. A HISTORY line of the result that
  holds such a character is written as ``RADIOSIM_HISTORY_LINE_JSON=`` and the
  whole line as a JSON string, the backslash, the quote and the space escaped
  too, so a line that already held ``\u00e9`` stays distinct from one that
  held ``é``; a line of printable ASCII is written as it is unless it starts
  with that prefix. Measured: 20 batches of 40 lines (the review's two lines
  ``literal \u00e9 and real é`` and ``literal é and real é``, a Windows path
  with backslashes, a line starting with the prefix, and 35 random lines from
  printable ASCII, backslashes, quotes, tabs, line breaks, DEL, ``é``, CJK and
  an emoji) were written to UVFITS and decoded with ``json`` from pyuvdata's
  HISTORY and from Astropy's cards: 800 of 800 lines equal; the 149 printable
  lines without the prefix stood as written. Measured: a layout
  under a folder named ``déjà 📡`` and an antenna named ``A<DEL>B`` both
  export, the record decodes to the exact path and name, and pyuvdata and
  Astropy read the DEL name back unchanged from ``ANNAME``. Measurement Set
  HISTORY is unchanged (UTF-8). The 8 UVFITS files of the row-111 grid above
  whose HISTORY is printable ASCII are byte-identical.
- Not changed, measured: a Measurement Set of antennas numbered 0, 7 and 255
  has 256 ``ANTENNA`` rows, 253 of them with an empty name, zero position and
  ``FLAG_ROW`` false. This is how pyuvdata writes a sparse numbering (the
  antenna number is the row index, as the Measurement Set definition makes
  it), and CASA 6.7.6's own ``importuvfits`` writes such rows for a UVFITS file
  numbered from 250. CASA's ``listobs`` lists the three antennas with their IDs
  and names, and pyuvdata reads back the three antennas; CASA's
  ``msmetadata.nantennas()`` returns 256.
- A run whose provenance does not fit the projection HISTORY is exported to
  UVFITS and Measurement Set instead of being refused after the run.
  RadioSim's own UVFITS and Measurement Set readers refuse a HISTORY over
  16,000 bytes; the formats set no such limit (pyuvdata 3.2.1, Astropy and
  python-casacore read back a 1,000,000-byte HISTORY line in both formats, and
  CASA 6.7.6 read a 100,000-byte line from a pyuvdata Measurement Set). The
  writer shortened the record only when the record alone was over 16,000
  bytes, and it counted the joined text while each reader counts its own way:
  the UVFITS header screen adds a newline per 72-character card, and
  pyuvdata's readers add their version line and, for a Measurement Set, about
  150 bytes of framing and a newline per row. The writer now computes each
  reader's count and shortens the record in a fixed order until all fit:
  first the instrument and beam snapshots become stubs (the one shortening
  there was before, so its files keep their bytes), then the telescope name
  leaves the instrument stub, then the history lines before RadioSim's own
  become one ``result_history_omitted=lines:N;sha256:...`` line. The record
  says what it omits, and every omitted item is in the HDF5 result (the
  summary JSON keeps the telescope name, history and beam, not the antenna
  table). A Measurement Set also keeps to its reader's 1,024 HISTORY rows: a
  result with 1,100 history lines was refused after the run and now exports
  with the last step. What remains after the last step is fixed text, digests
  and the solver and phase snapshots. Not budgeted: the UVFITS screen's
  262,144-byte bound on the whole primary header, so a result built through
  the Python API with many short history lines can still be refused after the
  run (3,082 one-character lines export from a 3-antenna result, 3,083 are
  refused); the two lines ``Simulator.run()`` writes do not come near it. Measured: 12 antennas with diameters 14,
  12 and 6 m (instrument snapshot 4,701 and beam snapshot 8,816 JSON bytes)
  were refused in both formats and now export with the first step. With 12
  antennas of one diameter in a sweep of 8 to 31 channels, UVFITS was refused
  from 16 channels and the Measurement Set from 18, by the read-back up to 23
  channels and by the writer from 24 to 31; all 48 runs of the sweep now
  export. Parent and new exports
  of an 11-run grid (2 to 40 antennas, 3 to 300 channels, one to three
  diameters, one run of 6 times, a cross-only run, layout paths with a space and with
  non-ASCII letters): the 8 UVFITS files that exported before are
  byte-identical and the 9 Measurement Sets identical in all 139 columns except
  ``HISTORY/TIME``; 4 of the grid's refused exports now succeed.
- VizieR and RACS catalogue loader notes (queue rows 36, 42, 44, 46, 54, 55,
  120 and 122).

  * **RACS names a network error.** A failed CASDA TAP query of ``racs`` is
    raised as a ``RuntimeError`` that names the server, the table and the
    region (or "no region") and chains the original error, as the VizieR
    loaders do. Before, the builtin ``ConnectionError`` and its subclasses
    passed through unnamed. ``TypeError``, ``AttributeError`` and
    ``NameError`` still pass through unchanged.
  * **Breaking:** a VizieR catalogue load with ``max_rows`` 0, a negative
    number or ``True`` raises ``ValueError`` before any request. astroquery
    reads 0 and -1 as "no row limit", so such a load downloaded every row
    the server selects, and without a ``region`` it was not stopped by the
    guard that asks for ``allow_full_catalog=True``. The configuration
    already required ``max_rows >= 1``; only the Python call took 0.
    ``realistic_foreground`` runs the same check among its checks that need
    no data, so such a ``max_rows`` in ``bright_catalog_kwargs`` for a VizieR
    catalogue raises before the diffuse map or the catalogue is requested.
    The recipe loads a catalogue that needs the network after the diffuse
    map, so without this the diffuse map was requested first; and with 0,
    ``nvss`` and ``vlass`` were refused as a whole-sky load holding Gaussian
    sources. Measured with a request spy (``gleam``, ``nvss``, ``tgss``,
    ``vlass``; ``max_rows`` 0, -3 and ``True``): 12 of 12 calls raise this
    ``ValueError`` with no diffuse and no catalogue request; ``max_rows=1``
    with ``gleam`` and ``nvss`` still reaches both loads. Not covered:
    ``racs``, whose loader refuses 0 and negative numbers when it builds the
    query, so in the recipe after the diffuse map is loaded and CASDA is
    probed, and which sends ``True`` as ``TOP 1``.
  * **The VizieR availability check asks the server the load queries.**
    Before a VizieR load or ``get_catalog_columns`` call, the TCP check
    probed ``vizier.cds.unistra.fr`` whatever server astroquery's VizieR
    client was set to query, so with CDS unreachable it refused a load the
    configured mirror would have answered, and it passed a load whose own
    server was unreachable. It now probes the host of the client that makes
    the query, and its error names that host. ``check_service("vizier")``,
    ``check_all_services()`` and ``radiosim status`` resolve VizieR's host the
    same way (new ``service_endpoint()``); ``check_service`` and
    ``require_service`` take an optional ``host``. The 15 recorded answers
    (``tests/fixtures/vizier_answers``), each loaded as recorded
    (``flux_limit=0``, ``max_rows=25``, ``row_selection="all"`` for
    ``mals_dr2``, ``vlass`` and ``wenss``) with no region and in a whole-sky
    cone, give the same request bodies and the same arrays as before in 30 of
    30 loads (724 rows). Their provenance differs in 30 of 30, in two fields
    only, through the next item: each answer stops at 25 rows, so
    ``flux_completeness_jy`` (was ``(0.0, inf)``) and
    ``flux_completeness_freq_hz`` are now ``None``.
  * **A VizieR load stopped at** ``max_rows`` **declares no completeness
    band.** Its ``provenance.flux_completeness_jy`` and
    ``flux_completeness_freq_hz`` are ``None``; they were the flux cut to the
    catalogue's upper bound, although such a load is not every catalogued
    source above the cut. The combiner reads that band to accept a diffuse
    map subtracted above a threshold (``check_physical_disjointness``), so a
    truncated catalogue could be accepted as filling the flux range the map
    no longer holds; the rule now reports the band as missing. A load that
    holds fewer rows than ``max_rows`` keeps its band. The loader counts an
    answer of exactly ``max_rows`` rows as stopped, so such a load loses its
    band even when the selection had no more rows. **Breaking** for
    ``realistic_foreground``: a ``max_rows`` in ``bright_catalog_kwargs``
    that the catalogue load reaches now fails the disjointness check of the
    recipe's combination, after the diffuse map is loaded. Under the default
    ``mixed_model_policy="error"`` the recipe raises ``ValueError``
    ("completeness metadata is incomplete"); under ``"warn"`` it returns the
    sky with one disjointness warning, and under ``"allow"`` without one.
    Before, it returned a sky under all three with no warning, although the
    sky could lack catalogued sources above the floor in both layers.
    Measured before and after on the recorded GLEAM EGC answer stopped at 50
    rows beside a stand-in Haslam map, one call per policy with and without
    ``max_rows=50``; without it the sky is built under all three, before and
    after, with no warning. Not changed: a
    ``racs`` load sends ``TOP max_rows`` and never compares the rows it gets
    with it, so one cut off there neither warns nor drops its band.

- ``subtract_bright_sources`` fills the subtracted pixels with a method you
  choose, recorded in the result. The old fill is removed: it seeded every hole
  with the mean of the whole channel, band-limited at ``3 nside - 1`` although
  its docstring said ``2 nside``, compared its step with the largest value of
  the whole channel, and returned after 80 iterations without error whether
  or not that test was met. Measured on NSIDE 32 holes of 2, 3 and 5 pixels at
  colatitude 80 deg, longitude 20 deg: with a dipole background ``20 + 10 n.a``
  K, ``a`` the unit vector along (0.3, -0.5, 0.81), the filled pixels were 3.9 to 4.4 K wrong where the truth spans 1.0 to 2.9 K
  across the hole, and with a step tolerance of 1e-12 (never met) it returned
  after 1, 5, 20, 80 and 400 iterations without error. On the real-map sample
  below it left 78 to 104 Jy of each 100 Jy source in the four quiet fields.

  - **Breaking:** ``inpaint_method`` is required whenever
    ``inpaint_mask_sigma > 0`` (the default 3) and refused when it is 0, as is
    every other ``inpaint_*`` argument. ``"harmonic"`` also needs
    ``inpaint_lmax`` (0 to ``3 nside - 1``, no default); ``inpaint_rtol`` and
    ``inpaint_max_iterations`` (defaults 1e-6 and 1000, before 1e-3 and 80)
    belong to it and are refused with the other methods. The choice, the band
    limit, the tolerances and the iterations taken in each channel are in
    ``source_subtraction_report.inpaint`` (``InpaintSettings``, new; ``None``
    when nothing was inpainted), which is saved with the provenance in skyh5
    files. A map subtracted without inpainting now records
    ``source_subtraction_method="gaussian_fit"`` (it recorded
    ``"gaussian_fit_inpaint"``).
  - ``"minimum_curvature"``: a thin-plate spline, the minimum-curvature surface
    of Remazeilles, Dickinson & Banday (2015) section 3.4.2, through the known
    pixels within 3 neighbour steps of each hole, on the plane tangent at the
    hole's centre. The paper does not say which pixels its spline used; the
    ring is this implementation's choice. A uniform slope on that plane comes
    back to rounding: at most 3.6e-14 K on values of 20 to 39 K over six NSIDE
    32 holes (one pixel, discs of 2 and 5 pixels, near the north pole, across
    RA 0, and an elongated 12 by 2.4 pixel hole). A quadratic ``20 + 30
    (n.b)^2`` K is not exact: 0.03 % of its span across a 2-pixel disc and 0.25
    % across a 5-pixel disc.
  - ``"harmonic"``: each hole starts at the mean of the known pixels bordering
    it; the channel is taken to harmonics up to ``inpaint_lmax`` and back and
    only the hole pixels are replaced, until converged. Converged means the
    remaining change estimated from the last two steps, ``d_k rho / (1 - rho)``
    with ``rho = d_k / d_(k-1)``, is at most ``inpaint_rtol`` times the largest
    absolute value of the known pixels bordering the holes (or ``d_k`` below 100
    float64 epsilons of it); otherwise it raises after
    ``inpaint_max_iterations``. A map band-limited at ``lmax`` 8 came back to at
    most 2.2e-8 K (values up to 31.6 K) in 6 to 20 iterations over holes of 2
    and 5 pixels and one across RA 0 (NSIDE 32, ``rtol`` 1e-9); the quadratic
    above, band-limited at 2, to 6e-10 K. At the full band limit 95 on a
    5-pixel hole (the same map, ``rtol`` 1e-6) it had not converged after 1000
    or 5000 iterations (last step 1.3e-4 and 2.4e-5 K against a target of
    1.9e-5 K) and raised. The two-step estimate can stop early when the steps
    do not shrink geometrically (the review measured 4.1e-5 K from the fixed
    point after 2 iterations against a target of about 6e-6 K: band-limited
    at 8, a 13-pixel hole, ``lmax`` 8), and on an exactly constant 5 K map the
    transform's own error (4.5e-4 K at ``lmax`` 95 for a 13-pixel hole, 5.8e-6
    K at 64 for a 79-pixel hole, the review's figures) keeps it from
    converging, so it raises there although the seed is already the answer.
  - ``"fitted_background"``: each filled pixel takes the planar background of
    its source's own Gaussian fit (the source with the nearest centre pixel
    where holes overlap). For a source of the fit's own form on a slope that is
    planar on the fit's tangent plane, the pixels within 2 pixels of the source
    came back to within 1.1e-13 K of that slope at three positions (colatitude 80 deg,
    3 deg and 88 deg; NSIDE 32, ``precise``).
  - Under every method: a hole with no known pixel around it raises, and so
    does a fill that takes a pixel of a channel that was positive at every
    finite pixel to zero or below (``InpaintError``, a ``ValueError``); NaN
    pixels are not judged, and a channel with a finite pixel at or below zero,
    or with no finite pixel, is not checked. Non-finite pixels, such
    as the outside of a partial-sky map densified with NaN, are not known: the
    two local fills skip them, the harmonic fill raises. Sparse maps are still
    refused before any subtraction. Each channel is filled with its own mask,
    so ``gate_mode="per_channel"`` leaves the channels it did not subtract
    unchanged under every method.
  - Real map, compared with the known truth. Sample: the Remazeilles et al.
    (2015) 408 MHz Haslam map averaged to NSIDE 128, eight 100 Jy Gaussians of
    FWHM 2 pixels added, subtracted with a catalogue at a 10 Jy limit,
    ``precise``. Four sit next to bright Galactic structure (l, b = 15, 1.5;
    80, 1.5; 300, -1; 0, 4 deg) and four in quiet fields (150, 60; 250, -55;
    40, 75; 200, -30 deg). Metrics: the rms error of the filled pixels against
    the truth, and the net flux left (positive) or taken (negative) within 6
    pixels of the source, against the truth.

    =======================  ==================  ==================  ===================  ==================
    method                   quiet: fill rms     quiet: net flux     structure: fill rms  structure: net flux
    =======================  ==================  ==================  ===================  ==================
    minimum_curvature        0.20 to 0.28 K      -0.18 to +0.91 Jy   1.8 to 32.0 K        +1.1 to +208 Jy
    fitted_background        0.15 to 0.54 K      -0.72 to +1.51 Jy   4.6 to 66.5 K        -85 to +16 Jy
    harmonic, lmax 64        0.90 to 1.65 K      -10.7 to +8.3 Jy    29 to 55 K           -268 to +42 Jy
    harmonic, lmax 128       1.09 to 2.96 K      -1.8 to +18.1 Jy    24 to 53 K           +119 to +305 Jy
    removed fill             12 to 17 K          +78 to +104 Jy      79 to 296 K          -1107 to -288 Jy
    no fill                  --                  -0.65 to +1.58 Jy   --                   -76 to +15 Jy
    =======================  ==================  ==================  ===================  ==================

    Next to Galactic structure the Gaussian fit itself is off (the "no fill"
    row), and no method recovers the truth there. At ``lmax`` 255 the harmonic
    fill did not converge on this map. The test is
    ``tests/unit/test_core/test_sky_inpaint_real_map.py``; it reads the map from the
    astropy download cache and is skipped when it is not there.
  - **Results change:** every map subtracted with inpainting. A 100 Jy source
    subtracted with its catalogue on a flat background (NSIDE 32, ICRS and
    Galactic grids) now leaves 0.052 and 0.046 Jy under
    ``minimum_curvature``, 0.034 and 0.028 Jy under ``harmonic`` at ``lmax``
    32, 0.027 and 0.023 Jy under ``fitted_background``, where the removed fill
    left 0.018 and 0.015 Jy; the frame test's tolerance rose from 0.05 to
    0.06 Jy for this. No characterization test subtracts sources, so no pin
    moved.
  - The detection limit of the ``subtract_bright_sources`` entry below, again
    for each method (same sample: one source on 5 K at six positions, 14 fluxes
    from 15 to 3000 Jy, FWHM 1.5 to 5 pixels, 10 Jy limit, ``precise``, 672
    maps per NSIDE; the harmonic fill at ``lmax = nside``, measured at NSIDE 16
    only). Maps counted removed with 10 Jy or more left, the most left, and the
    smallest source among them:

    - ``minimum_curvature``: NSIDE 16: 26 (32.24 Jy of 3000 Jy; 15 Jy at FWHM 5
      pixels, 10.03 Jy left); NSIDE 32: 10 (13.50 Jy of 3000 Jy; 15 Jy, 10.35
      Jy left); NSIDE 64: 1 (10.03 Jy of 53.35 Jy). The fill puts the unsubtracted
      wings of a wider source back into the hole, where the report sees them,
      so more sources are ``INCOMPLETE`` than before: the review's 100 Jy source
      of FWHM 4 pixels at NSIDE 32, RA 140 deg, Dec 30 deg leaves 38.25 Jy and
      is ``INCOMPLETE``.
    - ``fitted_background``: NSIDE 16: 69 (33.60 Jy of 3000 Jy; 39.31 Jy at FWHM
      5 pixels, 10.42 Jy left); NSIDE 32: 17 (13.72 Jy of 3000 Jy; 63.63 Jy,
      10.43 Jy left); NSIDE 64: 1 (10.31 Jy of 707 Jy). The review's 100 Jy
      source above leaves 10.24 Jy and is counted removed.
    - ``harmonic``: NSIDE 16: 21 (23.42 Jy of 1853 Jy; 24.28 Jy at FWHM 4
      pixels, 10.98 Jy left).

    Comparing the fitted baseline with a plane fitted to the known pixels 1 to
    3 pixels outside the patch does not close these: on the sample it marked
    21 of the 26, 5 of the 10 and none of the 1 ``minimum_curvature`` maps
    above, and 28 of 69, 6 of 17 and none of 1 ``fitted_background`` maps,
    marking no map with less than 10 Jy left; even the exact background leaves
    4 and 22 of the NSIDE 16 cases, because the rest is flux beyond the patch
    that the fitted Gaussian under-reads. On the real-map sample it misjudged
    the flux the baseline absorbed by 1.0 to 8.2 Jy in the quiet fields and by
    128 to 667 Jy next to Galactic structure, which would mark correctly removed sources
    ``INCOMPLETE``. It is therefore not used, and the limit stands as stated.
- A point catalogue combined with both a ``gate_mode="per_channel"`` map and a
  ``gate_mode="reference"`` map raises ``ValueError``. It was cut for the
  per-channel map without a message, which is wrong for the reference map;
  no single cut matches both.

- The UVFITS export of a ``complex64`` (``fast`` preset) result rounds each
  visibility to ``complex64`` once instead of twice. The convention-mapped cube
  was cast to ``complex64`` before pyuvdata phased it, and the phasing then
  rounded the product to ``complex64`` again. UVFITS now does what the
  Measurement Set export does: the mapping and the phasing run in
  ``complex128`` and the phased cube is rounded once. **Results
  change:** the visibilities of ``complex64`` UVFITS files.
  Sample: polarized five-source runs of 12 antennas (78 baselines with the
  autos), 8 times 437 s apart, 8 channels from 101.3 to 197.2 MHz; the real and
  imaginary parts are counted separately (39,936 per file). Metric: the stored
  component, read from the file, against the solver's value phased with 200-bit
  arithmetic (using the phased ``w`` of the projected object) and rounded once to binary32.
  Before, 10,360 components differed (linear receptors) and 10,464 (circular),
  and 5,138 with an unpolarized sky; after, none in all three. Linear polarized
  case, component error as a fraction of the largest ``|V|``: worst 8.0e-8
  before and 4.5e-8 after, RMS 3.0e-9 and 2.1e-9; the after values equal those
  of rounding the 200-bit reference once. A second sample with baselines up to
  39 km, 1.1 to 2.85 GHz, 10 antennas, 7 times (24,640 components): 6,446
  differed before and 7 after, by the ``float64`` error of the phase
  arithmetic, which grows with the phase and is set by ``|V|``, not by the
  part: the 7 lie at most 0.56 binary32 spacings from the exact value, and in
  the ``standard`` Measurement Set export of the same run 10 parts lie more
  than half a spacing off, the worst 1.65 spacings (a part of 9.7e-6 of the
  largest ``|V|`` at a phase of 1.0e5 rad). Parent and new exports of the same runs compared: 7
  ``complex128`` UVFITS files are byte-identical; in 7 ``complex64`` UVFITS
  files visibilities change (5,138 to 10,527 of 39,936 components in six,
  6,447 of 24,640 in the long-baseline one) while the primary header, weights,
  group parameters and antenna table rows do not; in 16 Measurement Sets
  (``complex128`` and ``complex64``, including flagged and subnormal data)
  ``DATA`` is bit-identical and the one column of 139 that differs is the
  wall-clock ``HISTORY/TIME``. ``scientific_sha256`` is unchanged in these
  runs. The UVFITS projection of a ``complex64`` result needs more memory: its
  ``tracemalloc`` peak (60 antennas, 19 times, 64 channels) rose from 359.0 to
  430.7 MB measured on the first projection in a fresh process (414.2 MB on a
  projection repeated in the same process; 359.0 MB either way before), the
  same as the Measurement Set projection's.
- A Gaussian source at a celestial pole now keeps its shape in the direct
  solvers, and the local derivatives behind the Q/U transport angle and the
  Gaussian axes are exact instead of finite differences. The Gaussian axes
  (``icrs_tangent_axes_enu``) were differences of Astropy
  ``directional_offset_by`` points, and Astropy's ``offset_by`` ignores the
  sign of the step for a start point with ``cos(lat) < 1e-12``; for such a
  source the East axis was exactly ``[0, 0, 0]`` and the North axis nearly so
  (exactly 0 at the pole, norm 9.3e-9 at colatitude 5e-13 rad), and it was
  solved as a point source. End to end through ``rime`` (60 x 20 arcsec FWHM at PA 30 deg, RA
  0.6 rad, sites at latitude +-85 deg, the 10 km east-west baseline, first of
  two times), the Gaussian-to-point amplitude ratio at the pole was 1 at both
  100 and 150 MHz and is now 0.066490 and 0.002245 (north pole), 0.082293 and
  0.003627 (south pole). These equal, to the six digits printed, the ratios of
  the same source 2e-12 to 1e-4 rad off the pole along its RA, on the old and
  the new code. The supplied RA names the axes of a source exactly at a pole.
  The new module ``core/apparent_tangents.py`` differentiates Astropy's
  pressure-zero ICRS to AltAz map (solar light deflection, aberration, one
  rotation) analytically, with the parameters from Astropy's ``erfa_astrom``.
  Measured against a 60-digit reference (the unit tests' oracle runs at 50
  digits) on 1,000 random directions at each of
  2 sites and 2 epochs, the largest transport-angle error (absolute, in the
  basis at Astropy's float64 alt/az) falls from 7.2e-12 to 2.2e-15 rad in
  ICRS, 9.7e-12 to 8.0e-16 in Galactic and 1.3e-11 to 1.2e-15 in FK5
  coordinates, and the largest error of a Gaussian axis component from 1.2e-11
  to 5.4e-16. Within 1e-3 rad of a pole the axes were further off: up to
  1.3e-8 in a component, now 4.2e-16 (17 colatitudes from 1e-11 to 1e-3 rad,
  both poles, 2 sites x 2 epochs). Polarized visibilities and Gaussian
  envelopes change accordingly. Next to the Sun the finite differences were
  further off: on 7 directions at each separation (one site and epoch) the
  angle error was up to 1.6e-9 rad at 0.3 deg from the Sun's centre and 1.0e-2
  rad at 0.0811 deg. It became at most 4.1e-15 rad at both against a
  reference that re-normalises ERFA's Sun vector, but 3.6e-12 rad against
  that vector as ERFA holds it (corrected in a later entry). The angle no
  longer uses ``offset_by`` or a copy of its 1e-12 threshold, accepts
  coordinates of any shape, and raises ``ValueError`` for an array of times
  (in ``icrs_tangent_axes_enu`` too, and, until a later entry, for one of
  length one) or for a frame whose map to ICRS is not a rotation (FK4 or an apparent frame;
  the solvers pass ICRS and Galactic coordinates). One limit is unchanged and
  is now in the docstring of ``tangent_basis_angle``: the angle follows
  catalogue North alone, and light deflection shears the map, so it differs
  from the rotation read from East by up to 2.0e-8 rad at 90 deg from the Sun
  and 2.6e-6 rad at 10 deg (9 directions at each separation).
  Six production characterization cubes move on osx-arm64, in both locked
  Python environments (five tapered-beam workloads and the full-efield one).
  Against the same runs with the reference's angles and axes, the largest
  difference falls from between 1.5e-13 and 2.1e-13 of the largest
  visibility to at most 1.4e-16 of it (Python 3.11). The historical pins are
  kept, under an ablation that restores the finite differences.
  The conversion of a Galactic HEALPix map to point sources rotates Q/U by
  the angle of the rotated Galactic North vector. It used the position angle
  towards the Galactic pole, whose error grows as about 1e-16 over the
  colatitude: up to 4.0e-12 rad on 480 pixels at nside 8192 (the first and
  last 40 and 400 random ones) and 4.9e-13 rad on the same choice at nside
  1024, now 3.3e-16 rad at both.
- **Breaking:** ``niell_mapping_function`` and ``simple_mapping_function`` raise a
  ``ValueError`` that names the function and the elevation when a direction is
  not above the horizon (``0 < alt_rad < pi``) or is ``nan``. The Niell functions
  used to return a number there: at 45 deg N on day 28, 37.36 (hydrostatic, sea
  level) and 57.14 (wet) at 0 deg, 56.31 and 130.23 at -0.57 deg, -10.77 and
  -10.88 at -5 deg, and ``inf`` at 0 deg for the hydrostatic function at 1073 m;
  ``1 / sin(el)`` returned ``inf`` at 0 deg and negative values below it.
  ``TroposphereJones.compute_jones_batch`` refuses the same directions through
  them; with ``minimum_elevation_deg: 0`` and a zenith opacity of 0.1 it used to
  return a matrix of modulus 152 at -0.57 deg. ``TroposphereJones.opacity_attenuation``
  refuses them too when called on its own, with or without an opacity; it used
  to return that gain of 152. No run through the solvers
  changes: both keep a direction only when its altitude is strictly positive,
  and the lowest altitude that reached a mapping function in six runs (five
  point-source runs with 3000 sources over 12 h, one NSIDE-16 HEALPix run over
  10 h) was 2.7e-4 deg. Those six cubes are bit-identical to before, as are
  540,960 values from 1e-12 deg to zenith: the mapping factors from pole to pole
  and from -430 m to 5 km, and ``T`` matrices at four latitudes.

  Two conventions of the Niell hydrostatic function that implementations do not
  share are now documented and unchanged. The height correction stays linear for
  a site below sea level, as in RTKLIB and GNSSTk; Orekit drops it there. At
  -430 m and 3 deg that changes the mapping function by 0.0253 in absolute
  terms, about 1.7e-3 of its value, or 58 mm on a 2.3 m zenith delay. The
  southern half-year is 182.625 days, as in RTKLIB and GNSSTk; Schueler (2001)
  and Orekit use 183 days. At 3 deg that changes the mapping function by at
  most 5.6e-4 in absolute terms, 3.8e-5 of its value, or 1.3 mm on a 2.3 m
  zenith delay (scan of southern latitudes every 2.5 deg and days every 0.25).

- ``realistic_foreground_sky`` makes the checks that need no data before any
  request. It loaded the diffuse map, then the bright catalogue, and only then
  checked the threshold chain, so a floor that had to fail downloaded the whole
  catalogue first: with the default ``haslam`` + ``gleam`` and
  ``bright_catalog_flux_min_jy`` of 3.29, 3.0 and 0.5 Jy (the scaled cut is
  3.294 Jy), one pygdsm construction and one VizieR table request each, then
  "Threshold-chain violation". Those three floors now raise the same message
  with no request of either kind. The catalogue's frequency comes from its
  registry entry (for WENSS, whose loaded rows decide between its parts' 325 and
  352 MHz, a floor is refused early only if it fails at both) and the diffuse
  subtraction from the registry or the ``provenance`` in ``diffuse_kwargs``. The
  confusion band, its dN/dS preset's frequency and an unsubtracted template
  (``gsm2008``, ``gsm2016``, ``lfsm``) are checked there too. What only the
  diffuse load can tell is checked before the catalogue is requested, and the
  whole check still runs on the loaded layers. A catalogue that needs no network
  (``test_sources``) is now loaded before the diffuse map, and one that
  the default ``mixed_model_policy`` is sure to refuse beside a declared
  template fails there, by name.
  ``nvss``, ``sumss``, ``tgss`` and ``vlass`` over the whole sky are refused
  by name before the download when the floor is at or below the flux the
  loader gives the table's brightest row of nonzero width (858.423, 105.805,
  9228.06 and 10.054172000000001 Jy, read back through the loader from VizieR
  on 2026-12-02): the recipe cannot rasterize a Gaussian and raised after the
  download. Loads that may hold no such row (a ``region``,
  ``max_rows``, a higher floor) are decided by the rows as before. With a
  ``region`` the combined sky's coverage is now ``PARTIAL_SKY`` with the
  region's footprint when every layer was loaded with that region and the
  diffuse layer fills it; it was ``UNKNOWN`` for a catalogue without a packaged
  survey footprint (GLEAM among them). "Loaded with that region" means no
  ``region`` in ``bright_catalog_kwargs`` or ``diffuse_kwargs``, or one built
  from the same numbers (a cone or box of equal centre and size; a union only
  as the same object). "Fills it" means the diffuse loader declares full-sky
  coverage or a footprint that contains the region's; a ``provenance`` in
  ``diffuse_kwargs`` that declares neither (``UNKNOWN``) leaves the result
  ``UNKNOWN``, and so does a region of other numbers in either keyword
  argument. No other field changes: over 129 recipe calls that loaded before
  (GLEAM from its recorded answers, ``test_sources``, and 16 VizieR names
  answered with no row; a stand-in pygdsm map; three precision presets), every
  field of the returned model is equal bit for bit, except the coverage, its
  fraction and its footprint in 13 calls with a ``region``.
- ``radiosim simulate`` settles the output path and format before the simulation.
  ``--output`` no longer defaults to ``visibilities.h5`` for every format: without
  it the artifact is ``visibilities`` with the extension of ``--format``, so
  ``--format summary_json``, ``ms`` or ``uvfits`` alone no longer fails on the
  extension. A path that does not match the format is still refused before the
  simulation (``--format summary_json --output result.json`` needs
  ``.summary.json``), and the message now gives a name that is accepted and, where
  the path names another format, that format.

  Refusals that came only after the simulation had run now come before it, in
  ``simulate`` and, where marked (c), in ``radiosim --config`` too:

  - a run UVFITS cannot hold (c): unevenly spaced or unequal channels, a channel
    width that is not the spacing (the 100, 150, 200 MHz example of the CLI help
    with ``--format uvfits``), or an antenna number above 16777216 (above 254
    at first; see the ``antenna_numbering`` entry). More than 255 antennas was
    refused here too at first; that rule is removed (first entry under Added);
  - for UVFITS, antenna names longer than 8 characters or not ASCII, antenna
    diameters that are not exact in single precision, and a telescope name that
    is not ASCII (c). UVFITS refused each of these after the run before as well
    (sample: one ``simulate`` run per case at the parent commit): "temporary
    UVFITS readback changed telescope metadata" for a 9-character name and for
    14.6 m, "standard input antenna identity must be unique" for two names
    sharing their first 8 characters, and "atomic UVFITS transaction failed" for
    a non-ASCII antenna name and for a non-ASCII telescope name. The message now
    names the rule, also from ``Simulator.save``;
  - for UVFITS, antenna names holding ``!`` or BEL, which pyuvdata's UVFITS
    reader deletes (c). Before, the run finished and UVFITS refused the name
    with "temporary UVFITS readback changed telescope metadata" (one run each).
    HDF5 and MS write such names, and they read back unchanged (one run per
    character and format);
  - for UVFITS, antenna names holding NUL (c). Before, all four formats refused
    such a name after the run and left no file (one run per format): UVFITS and
    MS with "telescope_snapshot.antennas[1].name must not contain NUL", HDF5
    with "instrument/antenna/name[1] contains a NUL byte", summary JSON with
    "summary strings must be NUL-free". HDF5, MS and summary JSON still refuse
    it only after the run. The UVFITS message says to remove the NUL; the other
    UVFITS rules still advise HDF5 or MS, which wrote one case of each listed
    rule (11 cases);
  - a name with a second dot for HDF5, MS or UVFITS, such as ``run.v1.h5``: the
    path check accepted it and the writer refused it;
  - an output directory that is not writable (c).

  ``radiosim validate`` reports the UVFITS rules for a ``workflow`` that saves
  UVFITS, and names the antenna rules as not checked when the instrument is not
  resolved. ``Simulator.check_result_format(format)`` makes the same check from
  Python without running anything. Refusals that still come after the run
  include the 16000-byte limit on the MS and UVFITS projection history, a
  character outside printable ASCII in a string the UVFITS projection history
  carries (a non-ASCII antenna layout path, or DEL in an antenna name), checks on
  the computed visibilities, and filesystem failures.

  ``radiosim validate`` no longer says that a step failed when an instrument source
  (``uvfits``, ``measurement_set``, or ``known_telescope`` with ``allow_network``)
  was only left to setup. Those checks, baseline selection among them, are listed
  under "Not checked because setup reads the instrument source", in the new
  ``PreflightReport.deferred``;
  ``withheld`` now holds only checks kept back by a failure. Its line for a
  failed instrument resolution, which ends "instrument resolution failed", now
  names baseline selection too. The report also carries the resolved
  ``instrument``.

  A ``channel_frequencies_hz`` or ``channel_widths_hz`` entry that YAML reads as
  text is rejected with its index, its text and a spelling of the number that YAML
  reads as a float, instead of "must be one-dimensional". PyYAML reads a number
  with an exponent as a float only with a decimal point and a signed exponent:
  ``1.0e+8`` is a float, ``1.0e8``, ``1e8`` and ``1e+8`` are text.

- **Breaking:** ``pyradiosky_file`` and ``skyh5_multifile`` now share one set of
  rules for reading, interpreting and refusing the entries, frames, channels,
  reference frequency and units of a skyh5 file (``load_skyh5`` follows
  ``pyradiosky_file``, except for the native polarized files it restores
  itself). The two loaders still differ for some files: ``skyh5_multifile``
  takes one channel per file, reads a file not named ``.skyh5``, which
  ``pyradiosky_file`` refuses, and returns a NESTED file in RING order (see
  :ref:`skyh5-file-rules`). Two differences this entry first listed, a HEALPix
  file with fewer than four Stokes rows and a frame name not in lower case, are
  now refused by both loaders (see the entry on skyh5 frames and point sets
  above). Results change for these files:

  - A HEALPix file in the Supergalactic frame loaded through ``pyradiosky_file``
    as a Galactic map with the same pixel values, because the loader looked for
    the text ``galactic`` in the frame name (``galacticlsr`` matched too). Both
    loaders now refuse every HEALPix frame other than ICRS and Galactic, naming
    the file and the frame. ``skyh5_multifile`` refused a Supergalactic file
    with a raw pydantic ``ValidationError``.
  - ``skyh5_multifile`` now honours the frame of older file layouts, where
    pyradiosky looks for it. A HEALPix file with the text entry ``Header/frame``
    and no ``Header/hpx_frame`` was read as ICRS whatever the entry said, and one
    with a text ``Header/hpx_frame`` raised a ``KeyError``. A file that states no
    frame is now refused by both loaders (see the entry on skyh5 frames and
    point sets above; this entry first kept it ICRS with a warning). A
    frame group without a ``frame`` entry, which pyradiosky reads as ICRS without
    a warning, is refused.
  - The default reference frequency of a ``pyradiosky_file`` point source file is
    its lowest channel; it was the first channel as stored. ``skyh5_multifile``
    already used the lowest. The reference flux, Q, U and V, ``ref_freq`` and
    the sources a ``flux_limit`` keeps change for a ``full`` or ``subband`` point
    file whose first channel is not its lowest, unless
    ``reference_frequency_hz`` is given.
  - ``pyradiosky_file`` scales a HEALPix file stored in float32 in a prefixed
    temperature unit (mK, uK, kK, ...) to kelvin in float64; it did so in
    float32, off by up to 1.03e-7 relative in the 384 I and Q values of an NSIDE-4
    file in mK.
  - Channels at most 1 Hz apart, in one file or in the files of a set, are the
    same channel and are refused, naming them; frequencies further apart are
    distinct. ``skyh5_multifile`` already did this; ``pyradiosky_file`` refused
    an exactly repeated HEALPix frequency only, and raised a raw
    ``ValidationError`` for an exactly repeated point frequency.
  - A frequency that is not finite and positive names the file; a single-channel
    ``full`` point file with one loaded through ``pyradiosky_file``. A
    logarithmic unit (``dex(Hz)``) or a structured one (``(Hz, Hz)``) is refused
    by name.
  - A HEALPix ``Data/stokes`` unit is read as astropy reads it and otherwise in
    the spellings RadioSim adds, in both loaders. ``JY/SR``, ``JY/STERADIAN``,
    ``K_RJ``, ``K (RJ)``, ``mK_RJ`` and ``KELVIN`` now load through
    ``pyradiosky_file`` too, and the text ``TK`` or ``MK``, which pyradiosky
    writes for tera- and megakelvin, through ``skyh5_multifile``. A unit of
    ``dex(K)`` loaded through ``skyh5_multifile`` as 10 K per unit and is refused.
  - ``skyh5_multifile`` refuses, as pyradiosky does, a ``Header/hpx_order`` other
    than ``ring`` and ``nested`` in any case (any other text, ``nest`` included,
    was read as RING), a ``Header/Nfreqs`` that is not a whole number, a HEALPix ``Data/stokes`` with more than one frequency or more than four Stokes
    parameters (the rest was ignored), a ``Header/freq_array`` of more than one
    frequency, and a ``Header/Ncomponents`` that disagrees with ``hpx_inds``. Both
    loaders refuse a ``Header/nside`` that is not a whole number (4.5 was read as
    4).

  Files that loaded through one loader or failed without reason now load through
  both: a file without ``Header/history``; a file whose text entries are
  variable-length strings (``AttributeError: 'bytes' object has no attribute
  'tobytes'`` from pyradiosky); in ``skyh5_multifile`` a HEALPix file without
  ``Header/hpx_order`` (RING, as in pyradiosky), a frequency stored without an
  axis, and a point file whose name does not end in ``.skyh5``.
  ``pyradiosky_file``, and ``skyh5_multifile`` for a point file, read a file of
  the first two kinds, or a HEALPix file whose unit pyradiosky does not spell
  (``JY/SR``, ``K_RJ``), through a rewritten copy of the whole file in the
  system temporary folder; the original is never written. If that copy cannot
  be made, for example for lack of space, the loader raises
  ``TemporaryCopyError``, an ``OSError`` that names the file and the folder.

  Errors about the contents of a file name it and are ``ValueError``. In a survey of 534 loads of valid, damaged and odd one-file and one-set
  inputs, 328 errors did not name a file before and one does not now (the
  ``frequencies`` cross-check of a ``skyh5_multifile`` set, which concerns no
  single file). Among them: a missing entry (``KeyError``), a group in place of a
  dataset (``TypeError``), an ``nside`` that is not a power of two, a point file
  in ``K sr`` (``UnitConversionError``; convert it to Jy first), a ``subband``
  HEALPix file of one to three channels (scipy's error about boundary
  derivatives: pyradiosky's cubic interpolation needs four), a requested
  frequency the file does not hold, and a file that is not HDF5. The frame
  mismatch error of a ``skyh5_multifile`` point set gives both frames with their
  attributes.

  Valid files load as before. Of 1942 loads (NSIDE-4 HEALPix and point files
  written by pyradiosky, not a full cross product of these factors: six pixel layouts, RING and NESTED, six units, float32
  and float64, four spectral types, ICRS, Galactic and six other point frames, Hz
  and MHz, three presets, no region, a cone and the whole sky; 1334
  through ``pyradiosky_file``, 384 through ``skyh5_multifile`` and 224 through
  ``load_skyh5``), all succeed on both versions, 1874 are identical in
  every field of the model, and the other 68 are the intended changes above: 64
  of float32 files in mK, uK or kK and 4 of unsorted point files read at the
  default reference frequency.

- ``HealpixData.is_sparse`` is now true for a full-sky map whose ``hpx_inds`` is
  not in ascending order. Such a map counted as dense, so ``require_dense`` and
  ``to_dense`` returned it with its columns in the stored order, and
  ``reordered``, ``zero_outside_mask``, ``cropped_to_mask`` and the conversion to
  point sources used column ``j`` as pixel ``j``. ``to_dense`` now places every
  column at the pixel ``hpx_inds`` names, and operations that need a dense map ask
  for it. The loaders reach this state for a full-sky file stored in another
  order and loaded with a whole-sky ``region``; their maps and pixel numbers are
  unchanged. The direct-sum solver reads each column with its own pixel number
  and is not affected; plotting, regridding and bright-source subtraction are.
  The answer is decided once, when the map is built (the map is frozen), so a
  read takes under 0.001 ms. For an NSIDE-1024 map that states all pixels in
  natural order, every read took about 100 ms when it compared ``hpx_inds``
  with a new full-length range. The check at construction adds about 1.2% to
  building a map with a full-length ``hpx_inds`` at NSIDE 1024 and 2048 (32 ms
  of 2.7 s, 112 ms of 9.7 s; one machine, under load) and nothing to a map
  without one.

- **Breaking:** ``pyradiosky_file`` (and ``load_skyh5``, except for the native
  polarized files it restores itself) now validates a HEALPix skyh5 file's
  ``Header/hpx_inds`` before pyradiosky reads it, with the checks
  ``skyh5_multifile`` applies. A non-integer, non-1-D or empty array, an entry
  outside ``[0, 12 * nside**2)``, a repeated entry, and a three-dimensional
  ``Data/stokes`` whose pixel axis differs in length from ``hpx_inds`` each
  raise a ``ValueError`` that names the file and the problem, for full-sky and
  partial-sky files, RING and NESTED, with and without a ``region``. What the
  same loads did before, measured on one-channel NSIDE-4 files in both
  orderings:

  - A full-length array with a repeated entry loaded with no error when no
    ``region`` was given: the pixel named twice (6, at positions 5 and 6) kept
    the later row and the pixel named by no entry (5) was 0 K. An array of 193
    entries, the whole grid and then pixel 0 again, also loaded, with pixel 0
    holding the last row.
  - A full-length array with negative entries between -192 and -1 loaded with no
    error when no ``region`` was given, the negative entries counting back from
    the end of the map. With -1 in place of 0, row 0 went to pixel 191 and was
    overwritten by row 191, and pixel 0 was 0 K. With -1 in place of 191, or
    with every entry shifted down by 192, the map was the valid file's. An
    unsigned 64-bit entry of ``2**64 - 1`` was read as -1.
  - A full-length array with an entry of 192 or 1000000 raised a bare
    ``IndexError`` when no ``region`` was given.
  - A 0-d ``hpx_inds`` loaded as a one-pixel sky.
  - Repeated, negative and too-large entries in a partial-sky file, and in a
    full-length array loaded with a ``region``, already raised ``ValueError``,
    without naming the file.
  - pyradiosky's reader already stopped non-integer (float, bool, complex and
    byte-string) and 2-D arrays and arrays whose length differs from the Stokes
    pixel axis, with a ``ValueError`` that does not name the file, and an empty
    array, with a bare ``IndexError``.

  No load of a valid ``hpx_inds`` changed in the sample tried: 1752 loads of
  NSIDE-4 files and one point file, not a full cross product of these factors:
  natural, reversed and permuted full sky, ascending and shuffled partial sky,
  all pixels but one and a single pixel; five integer types of ``hpx_inds``;
  RING and NESTED; K, mK and Jy/sr; ICRS and Galactic; 'full', 'subband',
  'spectral_index' and 'flat'; no ``region``, a cone and the whole sky; the
  precise and standard presets; the file's frequencies and explicit ones. The
  1584 that loaded before are bit-identical in every field of the model; the
  other 168 ('spectral_index' and 'flat' without frequencies) fail identically.

- The ``bbs`` loader now reads the following as DP3 does, where it misread or
  rejected them (``SkymodelToSourceDB.cc``). A right ascension with a negative
  zero hour field keeps its sign (``-00:30:00`` loaded as +7.5 deg, now
  -7.5 deg), and the ``h``/``m``/``s`` form subtracts the minutes of any
  negative hour (``-01h30m00s`` loaded as -7.5 deg, now -22.5 deg). A fixed
  value in the format line (``Type=fixed'POINT'``) takes no field of the rows;
  it used to take one, which shifted every later field. Double-quoted
  format-line values are read; they were ignored. ``LogarithmicSI`` also accepts
  ``t``, ``yes``, ``y``, ``1``, ``f``, ``no``, ``n`` and ``0`` in any letter
  case. A file without a format line whose first row holds a source type is read in DP3's
  default layout (``Name, Type, Ra, Dec, I, Q, U, V, MajorAxis, MinorAxis,
  Orientation``); the numeric 12-column layout is unchanged and stays in
  degrees. ``# (...)=format`` without a space is a format line. In a file with
  a format line, a row with zero polarization and a ``RotationMeasure`` stores
  Q = U = +0 (one or both could be -0). It needs no ``ReferenceFrequency``
  when it has no spectral terms and, if it gives Q = U = 0 rather than a zero
  ``PolarizedFraction``, a ``ReferenceWavelength``; a zero-polarization row
  with a ``SpectralIndex`` and no ``ReferenceFrequency``, or with Q = U = 0
  and neither reference, is still rejected (OSKAR's numeric layout reads Q, U
  and ``RotationMeasure`` as before). Sample: 4,000 generated
  files of one to three rows with these features, against DP3's own parser
  functions compiled from its source and linked to casacore. Metric: every
  stored field. 2,990 files load on both sides with equal Stokes values,
  reference frequencies, spectral terms, ``LogarithmicSI`` and Gaussian shapes
  and with positions within 2.7e-15 rad; RadioSim rejects the other 1,010, for
  the reasons in the next paragraph or, in 142 of them, for a value DP3 rejects
  as well. 3,000 generated files without these features load bit-identically
  to before.

  **Breaking:** where DP3, OSKAR and WSClean read a row differently, the row is
  rejected. An empty Stokes I field is 1 Jy in DP3 and 0 Jy in OSKAR and
  WSClean. A format without a Stokes I column gives 1 Jy in DP3 and 0 Jy in
  WSClean, and OSKAR refuses the file. RadioSim dropped such a row, or kept it
  at 0 Jy with ``LogarithmicSI=false``. An empty or missing ``MajorAxis`` or
  ``MinorAxis`` of a ``GAUSSIAN`` row, or an empty or missing ``Orientation``
  with unequal axes, is 1 arcsec or 1 deg in DP3 and 0 in the others, and
  RadioSim used 0. These were rejected in this release first; the entry for
  ``empty_field_convention`` above now reads them as the stated reader does.
  ``LogarithmicSI`` is read by its first letter (see above).

  More rejected rows raise a ``ValueError`` naming the file and the line. A
  position field without a number, such as ``h`` or ``d``, raised a bare
  ``IndexError``. Arithmetic beyond the floating-point range while a polarized
  row is evaluated raised a bare ``OverflowError``, or a ``ValueError`` whose
  only reason was "math domain error"; the message now names the fields
  involved. An ordinary-polynomial row with Stokes I = 0 that carries Q, U or
  V, also one whose Stokes I is 0 only in the model's flux precision
  (``1e-50`` under ``PrecisionConfig.fast()``), was refused by the model after
  every row was read, naming neither the file nor the row; it is now checked
  per row, so a file with a later bad row names this one if it comes first,
  and a row the flux limit removes is not checked. With a ``region``, a
  position the region filter refuses (a declination beyond a pole) raised
  astropy's error without a line; the row is now named. A file that is not
  UTF-8 text still raises Python's ``UnicodeDecodeError``, which names neither
  the file nor the line. In 120,000 generated files in the three layouts, with
  extreme and non-finite numbers (from ``5e-324`` to ``1e400``, ``inf`` and
  ``nan``) and malformed words, arrays and positions in up to six fields of a
  row, zero and negative Stokes I under both ``LogarithmicSI`` values, one to
  four rows, both precisions, and with and without a flux limit or a region,
  every exception was a ``ValueError`` naming the file and the line. On the
  same files the loader before this change raised 878 bare ``OverflowError``,
  1,655 model ``ValidationError`` and 565 ``ValueError`` without a line, and
  the 60,832 files that load give bit-identical models on both.

  ``write_bbs`` writes a file that ``load_bbs`` reads back to the same sources.
  It writes Stokes Q, U and V when any is present (V was dropped when Q and U
  were zero everywhere), Q and U beside every ``RotationMeasure`` (without
  them the file could not be loaded again, nor read by DP3),
  ``OrientationIsAbsolute='true'`` for Gaussian sources (without it DP3
  measures the position angle from the north at the phase centre; RadioSim
  measures it at the source), every spectral term (trailing zeros were cut, so
  a ``spectral_coeffs`` table could come back narrower or as None), each
  source's own reference frequency (a model without one got 100 MHz), and
  positions in degrees with every digit instead of sexagesimal microseconds.
  Sample: 1,500 generated models in standard and fast precision, whose
  ordinary-polynomial sources have the ``spectral_index`` the loader gives them
  (``c_0 / I``). Metric: bit-identity of every point-source array. All
  non-position arrays are bit-identical (an all-zero rotation-measure block
  loads as None, as before).
  Positions, on 10,000 directions: all 20,000 coordinates are
  bit-identical when they come from degrees, and 18,130 of 20,000 when the
  radians are arbitrary, the rest one unit in the last place away (at most
  8.9e-16 rad); before, none was, with errors up to 3.6e-11 rad (7.5e-6
  arcsec).

  **Breaking:** ``write_bbs`` refuses, before opening the file, a model the
  format cannot hold: a HEALPix payload, a per-channel spectrum, extra
  metadata columns, a source whose name and id differ, a name with a comma,
  quote, square bracket or line break, a name that starts with ``#`` or
  ``format=`` or has leading or trailing blanks, a ``reference_frequency_hz``
  that is zero, negative or NaN, a source without a reference frequency,
  a logarithmic source with non-positive Stokes I, a spectral index that is not
  the first spectral coefficient, Gaussian axes with a non-positive major one,
  and values that are not finite. See ``docs/migration_guide.md`` and
  :ref:`bbs-files` in the sky-model guide.
- The VizieR point-catalogue loaders load each number as the catalogue prints
  it, and a fetch says when it is not the whole answer.

  * **Values.** A loaded flux is the double nearest the printed number in Jy.
    Before, a mJy column was multiplied by the double 0.001, and a column
    VizieR declares in single precision (``Sp`` of ``vlssr``, ``Sint`` of
    ``lotss_dr1``, ``S178MHz`` of ``3c``; the sizes and position angles of
    ``tgss``, ``sumss`` and ``nvss``; ``SpMALS`` of ``mals_dr1``) kept its
    single-precision noise. A column is now read back through the decimal
    ``precision`` VizieR declares for it and scaled once by an exact power of
    ten (``VizierCatalogEntry.flux_unit_decimal_exponent``); MALS
    ``Freq`` / ``RefFreq`` in hertz are the nearest doubles too. A value its
    declared precision does not print raises. The one column that is not read
    back is MALS DR2 ``FluxTot``, printed with 19 digits: it is the correctly
    rounded thousandth of the parsed double. Sample: the rows VizieR serves for
    a 2 deg cone per catalogue (8 deg for ``vlssr``, no region for ``3c`` and
    ``gleam_gal``), at most 3,000 rows each, 20,535 rows in all on the CfA
    mirror and as many on IDIA, 2026-12-01. The cone centres (RA, Dec in deg):
    (180, +20) for ``tgss``, ``nvss`` and ``vlass``; (180, +40) for
    ``vlssr``; (180, +50) for ``wenss`` and ``lotss_dr1``; (180, +35) for
    ``lotss_dr2``; (60, -45) for ``sumss``; (298.8, -19.4) for both MALS;
    (60, -27) for ``gleam_egc``; (90, -27) for ``gleam_x_dr1``; (20, -27) for
    ``gleam_x_dr2``. Of their flux, spectral index, size, position angle and
    frequency columns no value now differs from the double nearest its printed
    text, ``FluxTot`` (3,000 rows) included. Before, the flux differed by 1 ulp
    in 76 of 287 rows of ``tgss``, 48 of 303 of ``wenss``, 71 of 264 of
    ``sumss``, 180 of 712 of ``nvss``, 262 of 1,199 of ``vlass``, 790 of 3,000
    of ``lotss_dr2``, 862 of 3,000 of ``mals_dr1`` and 363 of 3,000 of
    ``mals_dr2``, and by up to 2.6e8 ulp (6e-8
    relative) in 611 of 642 of ``vlssr`` and 2,275 of 3,000 of ``lotss_dr1``; in
    the rows of ``3c`` and the four GLEAM catalogues it did not (counts the same
    on both mirrors). ``RefFreq`` of MALS DR2 differed by 1 ulp in recorded
    answers of the test suite, in no row of this sample.
  * **Flux limit.** So a row printed exactly at the limit typed loads. Over the
    same sample, with the limit set to each row's own printed flux, 325 of 642
    rows of ``vlssr``, 762 of 3,000 of ``lotss_dr1``, 233 of 3,000 of
    ``mals_dr1``, 208 of 3,000 of ``lotss_dr2``, 75 of 1,199 of ``vlass``, 34 of
    712 of ``nvss``, 14 of 264 of ``sumss`` and 11 of 287 of ``tgss`` did not
    load before (none of the other seven catalogues); every one loads now. The
    cut sent to the server follows the same definition.
  * **Failed answers.** No VizieR answer is kept in astroquery's cache, which
    holds any HTTP 200 answer for a week, so an outage page no longer fails
    every retry until it expires (nor does ``get_catalog_columns`` keep one).
    An answer with rows raises if it also reports an error, has an HTTP status
    other than 200 or does not know a column it was asked for; before,
    astroquery parsed the rows and dropped the report. A fetch error, a
    network error included, is raised as a ``RuntimeError`` that names the
    server, the table and the cone or box (or "no region") and chains the
    original error; before, the builtin ``ConnectionError`` and its subclasses
    passed through unnamed. ``TypeError``, ``AttributeError`` and
    ``NameError`` are programming errors and still pass through unchanged. A
    multi-cone load with a failed cone already raised.
  * **Row limit.** A load whose query stopped at ``max_rows`` warns, and its
    ``provenance.notes`` say so: it is not a complete sample, and an identical
    request may return other rows. VizieR reports ``QUERY_STATUS="OVERFLOW"``
    whenever it sends as many rows as the limit, also when exactly that many
    match (VLSSr cone of 40 rows asked with limits 39, 40 and 41, both mirrors).
    An answer cut off without a ``max_rows`` raises.
  * A table with a name or identifier column that is not text (MALS DR1 ``ID``
    is ``int32``) raised ``TypeError`` ("Cannot set fill value of string");
    it is read as text, a masked entry as an empty string. A multi-cone load
    no longer emits astropy's ``MergeConflictWarning``: the answers' blank-value
    marker (``null="NaN"``) never equals itself, and is dropped before they are
    joined. Converting an empty point model to HEALPix says that it holds 0
    sources instead of asking for ``ref_frequency``. The ``3c`` entry's
    ``vizier_id`` is ``VIII/1A``, the catalogue of its table, and an entry whose
    ``vizier_table`` is not a table of its ``vizier_id`` is rejected.

  Loads of every recorded VizieR answer in the test suite (240 answers, each
  with every row selection, four flux limits and with or without a row limit,
  3,864 loads) were compared with the previous version: 1,544 are identical in
  every field, 1,388 have the same rows with values moved as above, 660 raise in
  both, and 272 loads of MALS DR1 answers that hold ``ID`` raised before and
  load now. Reload catalogue skies to get the printed values; the GLEAM and
  ``3c`` ones do not change.
- ``subtract_bright_sources`` takes a required ``gate_mode``, never inpaints a
  source it did not subtract, and reports what it did not remove. Unless a
  bullet says otherwise, every number below comes from one sample: one map of
  NSIDE 32 with a 5 K background, the ``precise`` preset (float64 maps), 10 Jy
  limit, Gaussian sources of FWHM 1.5 pixels whose pixels sum to the stated
  flux, the first source at RA 20 deg, Dec 10 deg and any others at RA 80, 140
  and 200 deg, Dec -20, 30 and -5 deg. "Left" is the map's total flux above the
  background, summed by the test, not read from the report. The numbers depend
  on the position, the preset, the width, the source flux and the NSIDE, and
  are not bounds. They were measured with the global-mean harmonic fill that
  the inpainting entry above removes; every number that depends on what the
  fill put back (the flux left after a subtraction) moves with the fill now
  chosen, and that entry gives the detection limit again for each method.

  - **Breaking:** ``gate_mode`` has no default. ``"reference"`` decides once per
    source, at ``frequency_hz``, for every channel; ``"per_channel"`` decides
    in each channel against that channel's flux, with per-channel inpainting
    masks and detection in every channel.
  - A candidate that fails the gate is left untouched. Before, it was inpainted
    in every channel: a 5 Jy source in a one-channel map kept 0.03 Jy, and one
    of 20, 8 and 4 Jy at 100, 150 and 200 MHz, with the threshold at either 100
    or 150 MHz, kept 0.002, 0.04 and 0.02 Jy. Now the 5 Jy source is bit-identical;
    of the second, ``reference`` at 150 MHz keeps all three channels
    bit-identical, ``reference`` at 100 MHz removes all three (0.002, 0.001 and
    0.001 Jy left), and ``per_channel`` removes the 100 MHz channel and keeps
    the other two bit-identical.
  - **Breaking:** the result is ``source_subtraction=INCOMPLETE`` (new status)
    when a candidate is not shown to be removed, and ``prepare_sky_model``
    refuses that beside a catalogue under its default policy. Before, all of
    these were ``ABOVE_THRESHOLD``: 100, 40 and 20 Jy catalogue sources with
    ``max_sources=1`` (60.07 Jy left); a 100 Jy source with a patch under 8
    pixels or a failed fit (100 Jy left); a 100 Jy source whose catalogue
    position was 3, 4, 6 or 10 pixels off (41.2, 115.4, 100.06 and 100.0 Jy
    left, the last one counted "ok=0/1"). The flux a misplaced position leaves
    depends on where the source sits. Over eight positions (the four above and
    RA 289.8, 290.9, 185.5 and 102.9 deg, Dec -45.5, -10.8, -8.4 and -46.7 deg,
    drawn with ``numpy.random.default_rng(5)`` as RA uniform in [0, 2 pi) and
    Dec = arcsin of a uniform in [-0.8, 0.8]), with the catalogue position moved
    north, 3 pixels off left 3.9 to 108.6 Jy and 2.5 pixels off 1.4 to 23.8 Jy
    (both presets). At RA 20 deg, Dec 10 deg,
    2.5 pixels off leaves 4.93 Jy: ``INCOMPLETE`` at a 4.9 Jy limit,
    ``ABOVE_THRESHOLD`` at 5 Jy.
  - A source wider than the fit can follow is ``INCOMPLETE`` too. With a
    catalogue, the shortfall from the catalogue flux is reported
    (``flux_left``). In automatic detection the fitted Gaussian's width is
    capped at FWHM 5 pixels; a fit that ends on that cap is reported as
    ``width_at_bound`` (new reason), and a balance of ``flux_limit_jy`` or more
    in either direction between the fitted Gaussian and the flux removed is
    reported (``flux_left``, or ``over_subtracted`` when more was removed than
    the Gaussian holds). Sample: one 100 Jy source at FWHM 1 to 12 pixels in
    steps of 0.5, at six positions (the four above and RA 225.0 and 323.0 deg,
    Dec 26.2 and -26.1 deg, drawn as above with ``default_rng(7)``), in
    detection and with a catalogue, under ``precise`` and ``standard`` (552
    maps). Before, detection reported sources of FWHM 5.5 to 10 pixels as
    removed with 29.4 to 70.3 Jy left (at FWHM 7 pixels and RA 20 deg, Dec 10
    deg, 50.85 Jy left, and the combination with a catalogue held 150.85 Jy for
    the 100 Jy source); they are now ``width_at_bound``. No status changed below
    FWHM 5.5 pixels or with a catalogue, and the reporting change moves no map
    (552 of 552 bit-identical).
  - Known limits of automatic detection, where ``ABOVE_THRESHOLD`` is not proof
    that the flux left is below the limit. Sample: one source on a 5 K
    background at the six positions of the bullet above, 10 Jy limit, NSIDE 16,
    32 and 64; at FWHM 1.5 to 5 pixels in steps of 0.5 with 14 fluxes from 15 to
    3000 Jy (12 spaced evenly in log, plus 53.35 and 94.87 Jy) under both
    presets (4032 maps), and at FWHM 3.5 to 5 pixels with 25 to 65 Jy in steps
    of 2.5 Jy under ``precise`` (1224 maps). The two presets gave the same
    status in all 2016 pairs, with the flux left within 0.021 Jy for our
    construction of the float32 maps (an independent construction of the same
    sample gave 0.012 Jy).

    * The report estimates what a detected source left as the fitted
      Gaussian's flux outside the patch plus what inpainting put back. The
      fit's planar baseline absorbs part of the source, which stays in the map
      uncounted (in four maps at NSIDE 32, ``precise`` -- 100 Jy at FWHM 4
      pixels, RA 140 deg, Dec 30 deg; 100 Jy at FWHM 3 pixels, RA 20 deg, Dec
      10 deg; 3000 Jy at FWHM 2.5 pixels, RA 140 deg, Dec 30 deg; 100 Jy at FWHM
      5 pixels, RA 80 deg, Dec -20 deg -- the baseline's excess over the true
      background inside the patch was 42 to 91 % of the shortfall; an
      independent check of 14 maps of the review cases gave 42 to 94 %), so the
      estimate reads low by a share of the source's flux that grows on coarser maps: the flux
      left minus the estimate was 0.15 to 8.6 % of the source at NSIDE 16, 0.03
      to 2.5 % at NSIDE 32 and 0.01 to 0.6 % at NSIDE 64. Where the estimate
      falls below the limit and the flux left does not, the source is counted
      removed. Maps of the sample counted removed with 10 Jy or more left
      (``precise``, both grids; on the 4032-map grid ``standard`` flagged the
      same sources):

      - NSIDE 16: 127, from 42.5 to 3000 Jy at FWHM 2.5 to 5 pixels. Most left
        in Jy: 52.35 Jy of a 3000 Jy source of FWHM 3 pixels (1.7 %); largest
        share: 13.13 Jy of 52.5 Jy at FWHM 5 pixels (25.0 %); smallest source:
        42.5 Jy (FWHM 5 pixels, 10.59 Jy left).
      - NSIDE 32: 31, from 39.31 to 3000 Jy at FWHM 2.5 to 5 pixels. Most left:
        12.83 Jy of 3000 Jy at FWHM 2.5 pixels (0.43 %); largest share and
        smallest source: 10.44 Jy of 39.31 Jy at FWHM 5 pixels (26.5 %).
      - NSIDE 64: 10, from 42.5 to 1853 Jy at FWHM 2.5 to 5 pixels. Most left:
        10.51 Jy of 707 Jy at FWHM 3 pixels (1.5 %); largest share and smallest
        source: 10.06 Jy of 42.5 Jy at FWHM 5 pixels (23.7 %).

      The cases of the review, at the six positions: 100 Jy, FWHM 4 pixels,
      NSIDE 32, counted removed at four positions, one with 10 Jy or more left
      (RA 140 deg, Dec 30 deg: 11.10 Jy against an estimate of 9.92 Jy); 94.87 Jy, FWHM 4.5 pixels, NSIDE 16, counted removed at two
      positions with 15.51 and 15.87 Jy left; 53.35 Jy, FWHM 5 pixels, NSIDE
      16, counted removed at all six with 12.33 to 13.35 Jy left; 3000 Jy,
      FWHM 2.5 pixels, NSIDE 32, counted removed at four with 5.74 to 12.83 Jy
      left; 3000 Jy, FWHM 3 pixels, NSIDE 16, counted removed at two with 50.80
      and 52.35 Jy left. The review measured 15.89, 14.29 (53 Jy), 15.14 and
      57.16 Jy for the last four at its own positions. Such a map passes the
      disjointness check, so beside a catalogue of the same source the source
      is counted twice: under the default policy the combined map held 3012.83
      Jy for the 3000 Jy source of FWHM 2.5 pixels at RA 140 deg, Dec 30 deg
      (NSIDE 32), and 111.10 Jy for the 100 Jy one of FWHM 4 pixels. Fixed
      later by measuring the flux left (row 121).
    * The gate reads the capped fit's integrated flux, so a source wider than
      the cap can be counted below the threshold and left whole, with the map
      ``ABOVE_THRESHOLD``. Where that starts depends on the source's flux. At
      NSIDE 16 and 32 (FWHM 5.5 to 12 pixels in steps of 0.5, ``precise``) it
      was from FWHM 6 pixels for 15 Jy, 6.5 for 20 Jy, 7.5 for 30 Jy, 8.5 for
      50 Jy, and 10 (two of six positions) or 10.5 for 100 Jy; a 300 Jy source
      was ``width_at_bound`` up to 12 pixels. In the 552 maps above (100 Jy,
      NSIDE 32) that is 26 of the 138 detection maps under each preset.
    * A source whose peak pixel is below ``detection_peak_fraction`` times the
      limit is never a candidate, and the map is ``ABOVE_THRESHOLD`` with the
      whole source in it. At NSIDE 64 that was 15 Jy from FWHM 3.5 pixels,
      24.28 and 25 Jy from 4.5, 30 Jy from 5, 50 Jy from 6.5 and 100 Jy from
      9 (up to 12); at NSIDE 16 and 32 every source of the sample was a
      candidate.

    Where it matters, give a catalogue: then the shortfall is measured against
    the catalogue's flux and reported.
  - ``provenance.source_subtraction_report`` (``SourceSubtractionReport``, new)
    counts every candidate in every channel as removed, below the threshold or
    not removed, and lists each unremoved one with its position, reason,
    catalogue flux and net flux removed. For a 100 Jy source with its
    catalogue position 2.5, 3, 4 and 5 pixels off, at the eight positions of
    the ``INCOMPLETE`` bullet, 100 Jy minus
    the reported net flux matched the flux left to 5e-14 Jy on float64 maps
    (``precise``) and 9.1e-6 Jy on float32 maps (``standard``).
  - **Breaking:** a catalogue with no point sources (empty, or HEALPix-only)
    raises ``ValueError``. Before, it fell back to automatic detection with the
    flux gate off: a 5 Jy source was removed at a 10 Jy limit.
  - **Breaking:** ``frequency_hz`` must be a channel of the map within
    ``frequency_tolerance_hz`` (new, 1 Hz by default, recorded in the report).
    Before, 180 MHz on a 150 MHz map logged a warning and used 150 MHz.
  - A catalogue's fluxes come from its declared spectrum (log-polynomial and
    sampled spectra included); before, only ``spectral_index`` was read. A
    sampled spectrum must hold every channel of the map.
  - ``prepare_sky_model`` cuts a point catalogue to match a ``per_channel`` map:
    a source enters a channel only where its own flux is at or above the
    threshold. Sample: four catalogue sources of 20, 8.89, 5; 4, 9, 16; 30, 30,
    30 and 3, 3, 3 Jy at 100, 150 and 200 MHz. The catalogue adds 50, 30 and 46
    Jy to the ``healpix_map`` result, to 1e-11 relative; uncut it would add 57,
    50.9 and 54 Jy.
  - **Breaking:** ``SkyProvenance`` and the YAML ``provenance_override`` gained
    ``source_subtraction_gate_mode``, required with ``above_threshold`` and
    ``incomplete``. ``haslam`` declares ``reference``. Merging maps that declare
    different thresholds or gate modes gives ``UNKNOWN``; different thresholds
    raised a ``ValidationError``.
  - Automatic detection finds a peak shared equally by neighbouring pixels: a
    100 Jy source split over two equal pixels was missed (100 Jy left, now
    0.02 Jy). The fit's starting width uses ``2 sqrt(2 ln 2)`` instead of 2.3548.
    With 2.3548 the maps of this sample, from sources that pass the gate in
    every channel, are bit-identical to before; the exact factor moves them.
    Sample: 100, 40 and
    20 Jy sources in three channels, FWHM 1, 1.5 and 2.5 pixels, with and
    without a catalogue. At the three positions named above the largest change
    is 1.1e-7 K under ``precise`` and 4.8e-7 K (one float32 step at 5 K) under
    ``standard``; over eight draws of three positions (drawn in turn from one
    ``default_rng(11)``, each draw RA uniform in [0, 2 pi) then Dec = arcsin of
    a uniform in [-0.8, 0.8]) it is up to 3.8e-4 K under ``standard``
    (median 4.8e-7 K), reproduced exactly by an independent construction of
    the same maps. Under ``precise`` the figure depends on round-off in how the
    float64 map is built and is not reproducible from the seed alone: we
    measured up to 1.4e-3 K (median 2.6e-6 K), an independent construction of
    the same draws 4.7e-5 K (median 4.7e-7 K), and further draws of the same
    generator reached 4.1e-3 K.

  See ``docs/migration_guide.md``.
- **Breaking:** under ``execution.simulator: mmode``, ``Simulator.run()`` now
  refuses a point source with a major axis greater than zero with
  ``UnsupportedConfigError`` issue ``mmode_point_morphology``, before any solver
  computation. The m-mode solver has no Gaussian envelope and ran such a source
  as a point, with no message. Measured on the qualified compact m-mode
  geometry (one source at declination -75 deg, 4 m east-west baseline, 2.5 m
  dishes, 50 to 52 MHz, ``lmax`` 16): Gaussian sources of 1 x 0.5 deg, 5 deg
  and 20 deg FWHM each gave a visibility cube bit-identical to the zero-size
  source and the same ``scientific_sha256``. On that baseline ``rime``'s
  Gaussian amplitude is 0.835 of its point amplitude for the 20 deg source; on
  east-west baselines at 150 MHz it is 0.0790 of it for a 2 arcmin source at
  3000 m and 0.172 for a 5 arcmin source at 1000 m (XX, one instant, the same
  source), so a point answer there is 12.7 and 5.8 times rime's.
  The trigger is rime's own rule for a Gaussian, ``major_arcsec > 0``. A
  positive minor axis with a zero major axis, a negative axis, or a NaN or
  infinite axis is refused as malformed with its own issue,
  ``mmode_point_morphology_malformed``. A nonzero position angle on a source
  whose axes are both zero is not refused (``MModeSimulator.validate_point_morphology``
  refused it before; it no longer reads the position angle), and a morphology
  block whose axes are all zero still runs. Each issue's hint names the first
  five offending rows of the resolved point-source payload, with
  ``source_name`` and ``source_id`` where the sky has them, and counts the
  rest. The refusal joins any ``mmode_public_*`` issues in one error. It is a
  stopgap until the m-mode solver models Gaussian sources: it lives in
  ``MModeSimulator.solve()``, so a direct ``solve_mmode()`` call bypasses it,
  and no governed m-mode file changed, so no m-mode ``scientific_sha256``
  moved. ``radiosim validate`` lists the source-shape check as not checked,
  because it needs the loaded sky.

- **Breaking:** the ``beams.aperture_physics`` transform now gives each
  aperture patch at ``u`` the factor ``exp(+i k s_perp . u)``, the
  per-element sign of the geometric phase ``K``; it used ``exp(-i k s_perp .
  u)``, so its beam was the physical pattern mirrored through the boresight,
  ``e_old(s) = e_new(-s)``. An excess path that grows toward North (or East)
  now steers the beam North (or East); it steered it South (or West). The
  surface term ``exp(-i 4 pi h / lambda)``, the aperture axes (ground-projected
  North and East, viewed from the sky, azimuth North through East) and the
  quadrature are unchanged; the sign is not a setting. The Ruze power
  diagnostic (``BeamSystem.evaluate_ruze_power_diagnostic``) uses the same
  aperture wavevector and changes with it. Measured on a 60-direction grid
  (altitude 30 to 90 deg in 15 deg steps, azimuth 0 to 330 deg in 30 deg
  steps), 14 m dish, 150 MHz, 0.1 m Zernike coefficients, support legs
  0.7 m wide with a 0.1 central diameter ratio:
  ``max |e_new(s) - e_old(-s)|`` is at most ``5.3e-16`` in all 22 configurations
  measured. Ideal pupils, a central blockage alone, even-``m`` modes
  (``Z_2^0``, ``Z_2^{+-2}``, ``Z_4^0``, ``Z_4^4``), and centrally symmetric
  leg sets (an opposed pair of equal widths, four legs 90 deg apart) with or
  without defocus change by at most ``5.8e-16`` in ``e``:
  round-off from evaluating the phase at the negated argument, not
  bit-identical, so the result digest of every run with an
  ``aperture_physics`` block changes (a run without one is untouched; its beam
  never reaches the transform).
  Odd-``m`` modes change ``|e|`` by up to ``0.20`` (coma ``Z_3^{+-1}``),
  ``0.13`` (trefoil ``Z_3^{+-3}``) and ``0.23`` (coma with a 0.2 central
  blockage). What decides whether a mask changes is central symmetry, not
  pairing. A centrally asymmetric leg set without a surface (one leg; legs at
  0 and 90 deg; a tripod at 0, 120 and 240 deg; all 0.7 m wide) changes ``e``
  to its complex conjugate exactly, by up to ``0.085`` in ``e`` and ``0`` in
  ``|e|``, which moves a visibility only between antennas whose beams differ
  (for example different diameters); so does an opposed pair of unequal widths
  (0.3 m at 0 deg and 0.2 m at 180 deg, 0.1 central ratio): ``6.1e-3`` in
  ``e``, ``0`` in ``|e|``. With 0.1 m of defocus added the 0.7 m tripod changes
  ``|e|`` by ``0.023``. The test that checked the surface transform compared it with a
  copy of its own integrand and could not see the sign; it is replaced by a
  phased-array oracle built from ``geometric_phase``, a closed-form steering
  test, and a stored OSKAR station beam (recorded version string
  ``2.12.3-dev 2026-03-06 a31fa3e``) of the same coma phase screen
  (``tests/fixtures/oskar_coma_station_answers.py``). The new transform matches
  it to within ``6.1e-15`` (largest complex difference over the 73 stored
  directions, measured ``6.04e-15``); the old one missed by ``0.418``. ``execution.simulator: mmode`` accepts
  ``aperture_physics`` beams and changes with them: on the SCI-004
  ``mmode_point_stokes_i`` family with a uniform 2.5 m aperture at 50 MHz, a
  0.5 m ``Z_3^1`` surface moved the visibilities by up to ``0.86`` (largest
  ``|V|`` ``1.85``), a 0.5 m ``Z_2^0`` surface by ``1.1e-15``. No
  characterization pin uses ``aperture_physics``; none moved.

- ``test_sources`` with ``distribution="random"`` (``create_test_sources``)
  now places sources uniformly on the sphere inside its declination band
  ``[max(-90, dec_deg - dec_range_deg), min(90, dec_deg + dec_range_deg)]``
  (``dec_range_deg`` defaults to 10). It drew declination uniform in degrees,
  which puts equal numbers of sources in strips of unequal solid angle, so
  sources crowded toward the band edge nearer a pole. It now draws ``sin(dec)``
  uniform between the sines of the band edges, a density proportional to
  ``cos(dec)``; every declination lies in the closed band. Sample: seed
  20261126, 10^6 sources. Full sky (``dec_deg=0``, ``dec_range_deg=90``),
  fraction with ``|dec| > 60`` deg against the exact 0.133975: 0.333324
  before (z = +585), 0.134110 after (z = +0.4). Default band (-40 to -20 deg),
  10 equal-solid-angle bins: largest bin deviation 10.7% before, 0.43% after;
  chi-square (9 dof) 3452 before (p = 0), 6.5 after (p = 0.69).
  **Breaking:** every ``distribution="random"`` realization has new
  declinations for every seed, and so new visibilities. The right ascensions
  and fluxes for a seed are bit-identical (the generator still makes one
  right-ascension, one declination and one flux draw, in that order), and
  ``distribution="uniform"`` is unchanged. ``configs/config.yaml`` and
  ``configs/receptor_circular_example.yaml`` use random mode, so their tier-6/7
  production and pre-exact-taper ablation digests are re-measured on
  ``osx-arm64-py311`` and ``osx-arm64-py312`` (two fresh processes each); the
  CI-harvested ``linux-64-py311`` and ``osx-64-py311`` ablation raw-cube cells
  of both configurations are dropped and fail closed until re-measured on
  those platforms. See ``docs/migration_guide.md``.
- The Measurement Set export rounds visibilities to ``complex64`` once instead
  of twice. It cast the convention-mapped cube to ``complex64`` before
  pyuvdata phased it, and the phasing then rounded the product to
  ``complex64`` again. The mapping and the phasing now run in ``complex128`` and
  the phased cube is rounded once, after phasing, for both ``complex128`` and
  ``complex64`` results, so a stored ``DATA`` value is the ``complex64``
  rounding of the cube phased in ``float64`` arithmetic. It is not correctly
  rounded with respect to the exact phased value where the error of the phase
  product, of the order of ``2.2e-16 * |V|`` times the phase in radians,
  straddles a rounding midpoint.
  Sample: a four-antenna array (10 baselines, six crosses with nonzero ``w``),
  four times 300 s apart, four channels from 150 to 180 MHz, five test sources.
  Metric: stored ``DATA`` against the cube phased in ``complex128`` and rounded
  once, counting values that are not bit-identical, and the per-component error
  in units of that component's ``complex64`` spacing. Before, for a
  ``complex128`` run, 114 of 640 values differed with a worst error of 12.2
  spacings and an RMS of 0.61 (unpolarized sky), and 200 of 640 with 19.3 and
  1.01 (polarized); for a ``complex64`` (``fast``) run, 82 and 181 of 640, worst
  7.1 and 134.8 spacings. After, all 640 are bit-identical in all four cases and
  the worst error is 0.50 spacings. As a fraction of the largest ``|V|``, the
  RMS error of the ``complex128`` runs fell from 7.8e-9 to 6.7e-9 (unpolarized)
  and from 5.8e-9 to 4.9e-9 (polarized). This change leaves UVFITS output, the
  solver result and ``scientific_sha256``, and every other Measurement Set
  column unchanged.
- ``radiosim validate`` now runs the setup checks that need no data, so it no
  longer reports these documents valid that a run then rejects. It resolved
  the document and stopped, so ``jones: {G: {}}`` (a block that is exactly the identity)
  validated and then failed at setup, and a HEALPix-sky document with
  ``execution.simulator: mmode`` validated and then failed at ``run()`` with
  ``mmode_public_components``; so did unknown antennas in
  ``receptors.overrides`` or ``instrument.diameter_overrides``, a baseline
  selection that selects nothing, a ``beams.squint`` feed label outside the
  antenna's receptor basis or an offset with no real displacement at some
  channel, a nonempty ``jones:`` section, ``beams.squint`` or a full-efield
  FITS beam under m-mode, and a plot request for an unimplemented renderer.
  ``validate`` now runs the new ``Simulator.preflight()``, which calls the same
  functions ``setup()`` calls (instrument and baseline selection, receptors,
  Jones inventory, beam assignments, and the beam plans ``load_beam_system``
  checks before its first handler, now shared as
  ``radiosim.core.beam.runtime.check_beam_plans``) and the m-mode solver's own
  public-scope rules on what the document decides, plus the workflow checks
  ``radiosim --config`` makes before any directory work. Each check runs
  whenever its inputs resolved, so independent rejections are reported
  together, each with the message a run prints, and the exit code is 1; a
  check that needs a failed step is listed as not checked. It still loads no
  sky, reads no beam data (path resolution only opens each input file to
  confirm it is readable), builds no beam evaluator, allocates no backend and
  touches no network: its success line now reads "Configuration is valid as a
  document: it passed the data-free checks listed below", and it lists what a
  run still builds or loads and can still reject, including the beam
  evaluators (so a beam precision this platform cannot represent is still
  found only at setup). An instrument source that reads a whole dataset (``uvfits``,
  ``measurement_set``) or may use the network (``known_telescope`` with
  ``allow_network``) is listed as not checked rather than resolved.
- The ``radiosim init`` template is a valid, runnable document. It named an
  ``antenna_layout.txt`` that ``init`` did not create, so it failed validation,
  and with ``save_results: false`` a run of it wrote no file. ``init`` now
  writes the five-antenna HERA-like layout next to the template (the
  repository's ``antenna_layout_examples/`` is not in the installed package),
  places the array at the HERA site, saves an HDF5 result to
  ``output/starter/visibilities.h5`` beside the template, sets
  ``offline: true`` and ``collision_policy: suffix``, and prints what the
  template simulates and where the result goes. It asks before overwriting
  either file. ``create_default_config`` returns a ``DefaultConfigFiles``
  record naming both files and the result directory.
- ``realistic_foreground_sky`` now builds at its documented defaults. With no
  ``region`` it called the bright catalogue's VizieR loader with neither a
  region, ``max_rows`` nor ``allow_full_catalog=True``, and the loader refused
  ("requires region=..., max_rows=..., or allow_full_catalog=True"). So the
  default call failed through all three routes: the function,
  ``loader_registry.resolve_callable("realistic_foreground")`` and a YAML
  source ``{kind: realistic_foreground}``. It failed the same way for every
  registered VizieR point catalogue as ``bright_catalogs`` (``gleam`` and its
  aliases, ``nvss``, ``tgss``, ``wenss``, ``sumss``, ``vlssr``, ``3c``,
  ``vlass``, ``mals``, ``lotss``). Without a region the recipe now passes
  ``allow_full_catalog=True`` to a loader that has the guard (its flux floor
  bounds the download) and logs it at ``INFO``. An ``allow_full_catalog``,
  ``max_rows`` or ``region`` in ``bright_catalog_kwargs`` overrides this, so
  ``{allow_full_catalog: false}`` restores the refusal. RACS has no such guard
  and gets no new keyword. Loads that already worked (explicit
  ``allow_full_catalog=True``, a ``region``, ``max_rows``) give bit-identical
  maps, point arrays, dtypes and provenance. Live check against the CfA mirror
  on 2026-11-26, at the literal defaults with ``nside=16``, 150 and 180 MHz,
  and ``PrecisionConfig.precise()`` (float64 maps): the bright layer (total map
  minus the ``haslam`` map loaded alone) held 1,745 GLEAM EGC sources
  (``Fpwide >= 3.3`` Jy, 22 without ``alpha`` given -0.8) in 1,099 pixels. It
  was compared with an oracle built from a raw ASU-TSV fetch of
  ``VIII/100/gleamegc`` (``S = Fpwide (nu / 200 MHz)^alpha``, nearest-pixel
  RING binning, ``T = S c^2 / (2 k nu^2 Omega_pix)``). The worst per-pixel
  relative difference was 4.5e-14 (median 2.9e-15), every pixel within the
  ``total - diffuse`` rounding budget of one ulp of the total plus four
  ulps of the oracle. Re-measured on 2026-12-02 from the recorded rows against
  the same formula in 50-digit arithmetic, the largest fraction of that budget
  is 0.492 at 150 MHz and 0.497 at 180 MHz; a float64 oracle adds its own
  rounding, so the fraction near one half depends on how it is evaluated. The
  worst relative difference is in a 180 MHz pixel where the bright layer is
  0.924 K and the diffuse layer 617.74 K (total 618.67 K). Empty pixels were
  exactly 0, and the summed flux agreed to 1 ulp (14457.2261 Jy at 150 MHz).
- The direct solvers' Q/U transport angle (``tangent_basis_angle``) is now
  right for a source exactly at a coordinate pole. It differentiated the
  Astropy transform between ``directional_offset_by(0, +step)`` and
  ``(0, -step)``, but Astropy's ``offset_by`` treats any start point with
  ``cos(lat) < 1e-12`` as the pole itself and ignores the sign of the
  distance there, so both offsets were one point, or two points on one
  meridian. The angle came out as exactly 0 at an exact pole and for
  colatitudes up to 2.3e-13 rad (4,000 colatitudes from 0 to 4.8e-13 rad, 3
  RAs, both poles, 2 sites x 2 epochs), and from a near-zero difference vector
  up to 1e-12 rad. Measured against an independent oracle (explicit meridian
  points through the same public transform, sixth-order Richardson) at both
  poles, 8 RAs, 2 sites, 2 epochs, ICRS and Galactic frames, the angle error
  fell from up to 3.14 rad to at most 5.2e-12 rad. The error that matters for Q/U (the angle modulo
  pi) reached 1.2 rad anywhere below 1e-12 rad colatitude (241 colatitudes
  from 0 to 1.2e-12 rad, 3 RAs, both poles, 2 sites x 2 epochs).
  The supplied longitude now defines the tangent basis at a pole, as
  ``icrs_to_galactic_tangent_angle`` already documented: catalogue North
  is the direction of increasing latitude along that meridian, and the
  angle is the limit of the angle along it. Points inside the pole branch
  are offset along their meridian directly; every other direction keeps
  its previous angle bit for bit (checked on 20,400 directions in ICRS,
  FK5 and Galactic, 2 sites x 2 epochs, with and without a mask). End to
  end through ``rime``, in the linear and the circular basis, a polarized
  source at a pole and the same source 1e-10 rad off it along its RA now
  differ by at most 1.8e-8 of the polarized flux (maximum over 3 baselines,
  2 times, 2 channels and 4 correlations, sites at latitude +-85 deg; the
  source has RA 0.6 rad and I, Q, U, V = 5, 1.2, -0.8, 0.3 Jy), where they
  differed by 0.365 to 0.411 of it at offsets of 1e-4, 1e-5, 1e-6, 1e-8 and
  1e-10 rad. HEALPix maps have no pixel centre at a pole and are
  unaffected. The m-mode solver does not use this function; it keeps
  catalogue Q/U in the ICRS basis (a known open defect), so a pole
  source's m-mode visibilities still ignore its RA.
- The VizieR point-catalogue loaders send the flux limit to the server as a
  token VizieR accepts on the column and that never excludes a row the
  loader's own cut keeps. The cut is now stated once: a row loads exactly
  when its loaded flux in Jy is at or above ``flux_limit``. The loader used to
  send the float
  quotient ``flux_limit / factor`` as ``>=<repr>``, which failed two ways:

  * WENSS ``Sint`` is an ``int32`` column and VizieR rejects a cut with a
    fraction on it ("Unrecognisable token"), which the loader raised as a
    ``RuntimeError``. Of the 20,000 whole-mJy limits from 1 mJy to 20 Jy,
    2,712 were sent with a fraction and raised (0.043 Jy as
    ``Sint>=42.99999999999999``, 4.001 Jy as ``Sint>=4001.0000000000005``),
    as did every one of the 18,000 non-whole limits in 0.1 mJy steps up to
    2 Jy (0.0425 Jy as ``Sint>=42.5``) and a limit just above a row (the
    double after 0.383 Jy as ``Sint>=383.00000000000006``). WENSS now sends
    the least integer whose loaded flux reaches the limit (``Sint>=43`` for
    0.043 and 0.0425 Jy), declared by the new registry field
    ``VizierCatalogEntry.flux_col_integer``; a load raises if VizieR serves
    the flux column with another type than the registry declares.
  * VizieR compares a column it prints with ``precision="E18"`` (MALS DR2
    ``FluxTot``) at a value a few ulps from the printed one, in either
    direction, so a cut equal to a row's flux could exclude it. With the
    limit set to each row's own flux, the parent's cut loses 20 of the 135 rows
    of the 0.3 deg cone at (169.7877, -6.0254) deg (no selection, no flux
    limit; CfA and IDIA, each row asked for in a 2 arcsec cone, remeasured
    2026-12-01); none is lost now.

  A float column's cut is now the limit in the column's unit lowered by one
  part in 2**21 of its magnitude and rounded down to 9 decimals (1 mJy on
  NVSS is ``S1.4>=0.999999523``); VizieR can then return rows just below the
  limit, which the loader drops. A cut beyond 10**15 in the column's unit is
  sent as that bound and one below its negative is not sent. A non-finite
  ``flux_limit`` now raises ``ValueError`` before any request (VizieR
  rejected ``>=nan`` and ``>=inf``); a negative one, possible from Python,
  keeps negative fluxes down to it. The row rules are judged only on the rows
  at or above the limit: a row below it no longer hides a server that
  ignored the rules (an empty model became an error) or turns an empty
  selection into an error. The server behaviours are measured on the IDIA and
  CfA mirrors on 2026-11-26.
- ``wenss`` loads each source once, from one survey part, at the frequency
  its part was observed at. ``VIII/62/wenss`` joins the main catalogue
  (``Frame`` ``WNH...``, 211,234 rows) and the polar catalogue (``WNP...``,
  18,186 rows; no other prefix occurs), and lists each multicomponent source
  once as a whole (``flg1 = M``, 10,904 rows) and once per component (``C``,
  22,811 rows; Rengelink et al. 1997, Sect. 3.2). The loader took every row
  and labelled it 325 MHz, so (whole table, CfA mirror, 2026-11-25) the
  ``C`` rows put 4,787.5 Jy, 12.58%, on top of the 38,060.6 Jy of the ``S``,
  ``M`` and ``E`` rows; the polar part's 2,132.8 Jy, observed at 352 MHz,
  was placed at 325 MHz, about 5.7% off when scaled with the default
  spectral index of -0.7; and where the parts overlap (+74.5 to +75.8 deg)
  659 polar rows (137.5 Jy) have a main row within 30 arcsec, so that sky
  loaded twice. Now:

  * ``row_selection`` picks how a source loads: ``sources`` (default; ``S``,
    ``M`` and ``E`` rows, sent to VizieR as ``flg1!=C``), ``components``
    (``S``, ``C`` and ``E``, sent as ``flg1!=M``) or ``all`` (every row of
    both parts, the old behaviour apart from the frequency). ``E`` sources
    have no component rows and load whole in both. ``kind: wenss`` accepts
    and validates ``options.row_selection``. ``VizierRowRule`` gains
    ``exclude_value`` (one text value whose rows are dropped; VizieR's
    ``!=`` form), since a text list cannot be sent to VizieR.
  * Each row's ``ref_freq`` is its part's frequency, read from its ``Frame``
    prefix: 325 MHz (``WNH``) or 352 MHz (``WNP``). The registry entry's
    ``survey_parts`` (``VizierSurveyParts``) holds the parts; a row of no
    known part raises. The model's ``reference_frequency`` stays 325 MHz,
    the flux limit applies to each row's ``Sint`` at its own part's
    frequency, and the provenance completeness band is stated at the highest
    frequency of the parts the loaded rows come from (352 MHz when any polar
    row loads, or when no row loads), where it holds for any falling or flat
    spectrum.
  * Outside ``all``, a source both parts list loads from the polar part,
    which is the quieter one where they overlap (median ``Nse`` 2.4 against
    6.7 mJy/beam over each part's rows at +74.5 to +75.8 deg). A main-part
    source (an ``S`` or ``E`` row, or an ``M`` row with its ``C`` rows) is
    not loaded when any of its rows has a polar row within 60 arcsec, and
    then none of its rows loads, so a multicomponent source never leaves
    components behind. The 602 such sources (638 rows) are packaged with the
    registry (``registry/wenss_overlap.py``, as ``(RA, Dec, Sint)`` of each
    row), so the rows a region loads do not depend on what lies outside it:
    a cone holding a main row but not its polar partner still leaves the
    main row out. No other row of either part is dropped. ``max_rows``
    counts rows before this (a load can hold fewer).
  * ``VizierRowRule`` exclusion rules take the column's documented values
    (``allowed_values``; ``S``, ``M``, ``C``, ``E`` for ``flg1``), and a
    returned row whose value is blank, masked or another value raises
    instead of being kept.

  Why 60 arcsec: across the overlap a main source's nearest polar row is
  within 25.44 arcsec for 602 sources (median polar/main flux ratio 0.946 over
  the 595 matched groups; 352 and 325 MHz at spectral index -0.7 predict
  0.946), and no main source has its nearest polar row between 25.44 and 113.9
  arcsec, so every radius in that gap selects the same sources; 60 arcsec is
  about one beam. Whole table at flux limit 0 (CfA mirror, 2026-11-25;
  229,412 rows with ``Sint >= 0``): ``all`` loads 229,412 rows (42,849.458
  Jy), ``sources`` 205,999 (37,924.946 Jy, 0.356% below the ``S`` + ``M`` +
  ``E`` total of 38,060.630 Jy) and ``components`` 217,888 (37,801.988 Jy,
  0.358% below the ``S`` + ``C`` + ``E`` total of 37,937.662 Jy), each row
  for row equal to an independent reading of the table; the difference is
  the dropped main rows (137.017 and 137.007 Jy) less the 8 rows with
  negative ``Sint`` (-1.333 Jy) that the limit excludes. No ``M`` row loads
  with any of its ``C`` rows. Every dropped source has a polar row within
  25.44 arcsec of one of its rows, so no catalogued source is lost. Per row
  it holds for 636 of the 638 dropped rows; two component rows,
  B1816.6+7458B and B2118.4+7458B, lie 27.2 and 125.5 arcsec from every polar
  row while their ``M`` rows lie 17.7 and 6.2 arcsec from one (remeasured on
  the whole table, CfA, 2026-12-02; this entry said "every dropped row" and
  "25.4", which rounded down the largest source distance, 25.437 arcsec).
  Afterwards no main row has a polar row within 60 arcsec; one has within 120
  arcsec (B0404.0+7524,
  58 mJy where the main part's local noise is 15.4 mJy/beam, 114 arcsec from
  a 43 mJy polar source: too far apart to be one detection) and 17 within
  300 arcsec (``sources``). Before (every row): 659 polar rows had a main row
  within 30 arcsec (137.5 Jy). In the 1 deg cone at (0, +75.2) deg
  ``sources`` loads 59 rows (8.811 Jy) and ``components`` 60 (8.810 Jy),
  where every row was 81 (12.683 Jy); in the 1 deg cone at (180, +50) deg
  ``sources`` loads 62 rows (10.906 Jy) and ``components`` 68 (10.921 Jy),
  where every row was 73 (12.675 Jy).

- Every ``wenss`` load that returned a row raised ``TypeError: Cannot convert
  fill_value nan to dtype int32``, on every region shape and with
  ``max_rows``. VizieR serves the WENSS integrated flux ``Sint``
  (``VIII/62/wenss``, mJy) as ``int32``, astroquery parses every column to a
  masked column whether or not an entry is masked, and the VizieR column
  reader filled masked columns with NaN before converting them, which NumPy
  cannot do for an integer array of any width, signed or unsigned. The reader
  now converts a column's own values to float64 and sets masked and
  non-finite entries to NaN: floats widen exactly, integers convert exactly
  (each must convert back to itself, true of every integer of magnitude up
  to 2**53; a larger one that float64 cannot hold raises), and decimal text
  is parsed. A boolean, complex or object column, or text that is not a
  number, now raises a ``TypeError`` naming the catalogue and column; before,
  a masked boolean entry read as 1.0, the rest of such a column read silently
  as numbers, and complex values lost their imaginary part. The RACS TAP
  reader now raises on such a column instead of falling back to its
  row-by-row parser, and a per-row frequency column (MALS ``Freq`` /
  ``RefFreq``) is read the same way: an integer one is exact rather than
  rejected for declaring no decimal precision, and a boolean one raises
  instead of reading as 1 MHz.
  Checked on the IDIA mirror (``vizier.idia.ac.za``) on 2026-11-25: the 1 deg
  cone around (180, +50) deg loads 73 rows (12.675 Jy), the rows the audit's
  frozen reference (CfA mirror, 2026-11-18) and the whole table (229,420 rows,
  downloaded the same day) list there; a 10 arcsec cone, the 3 deg cone at
  the default 0.1 Jy limit (221 rows), a 2 x 2 deg box, a two-cone union and
  ``max_rows=25`` load as many rows as an independent reading of the same
  answers selects. Every position is within 2.53 float64 ulps of the exact
  value of its sexagesimal text in the 3 deg cone (all 685 rows; 2.19 in the
  73 rows of the 1 deg cone; both cones around (180, +50) deg, CfA, remeasured
  2026-12-02; largest values 2.5290 and 2.1937, rounded to two decimals).
  WENSS has no null entry in any column; a null ``Sint`` (tested by blanking
  one in a captured
  answer) is not loaded. Empty selections (10 arcsec, 1 and 3 deg cones, a
  box, ``max_rows`` alone and a two-cone union) still give an empty model
  with one warning, unchanged. The registry's WENSS description said "325
  MHz, ~229k sources, dec >= +30 deg"; it now says the table holds 229,420
  sources north of +28.6 deg, and that the polar part (above +74.5 deg) is
  at 352 MHz, which the loader still labels 325 MHz. Not changed here: the
  catalogue lists each multicomponent source (``flg1 = M``) and also each of
  its components (``C``), and both are loaded (in the 1 deg cone the 11
  ``C`` rows carry 1.769 of the 12.675 Jy); and where the main and polar
  parts overlap (+74.5 to +75.8 deg) a source can be listed by both (in a
  1 deg cone around (0, +75.2) deg, 21 of the 41 polar rows have a main-part
  row within 30 arcsec, median 6.0 arcsec).

- The Niell (1996) hydrostatic mapping function (``jones.T`` with
  ``mapping_function: niell``, the default; ``niell_mapping_function``;
  ``TroposphereJones.mapping_factors`` and ``delay_s``) now subtracts the
  seasonal amplitude, ``xi_avg - xi_amp cos(2 pi (doy - 28) / 365.25)``, so it
  peaks in the local winter. It used to add it, as Niell's eq. (5) is printed
  in JGR; that plus sign is a recognised misprint (RTKLIB's ``tropmapf()``
  note on the paper's eqs. (4) and (5), Foelsche & Kirchengast 2002 eq. 10, and
  Niell's own Fig. 2, which shows the hydrostatic function largest in winter).
  The old sign put each latitude's summer coefficients in its winter and vice
  versa.
  At 45 deg N on day 28 at sea level the hydrostatic function was 10.10566 at
  5 deg elevation and 14.57568 at 3 deg; it is now 10.15176 and 14.69904 (low
  by 0.0461 and 0.1234). On the 2.3070 m Saastamoinen zenith delay of
  1013.25 hPa at sea level that is 106.3 mm (0.355 ns) and 284.6 mm (0.949 ns)
  of slant path, 0.334 and 0.895 rad of phase per antenna at 150 MHz. The
  largest error, at ``|latitude| >= 75`` deg on day 28 or half a year later,
  was 0.0124 at 10 deg, 0.0669 at 5 deg and 0.1741 at 3 deg. Between 15 deg
  S and 15 deg N, where the amplitude is zero, and for the wet function,
  nothing changes. On a grid from pole to pole, across the year, from sea
  level to 5 km and from zenith to 3 deg, the function now agrees with a
  40-digit evaluation of the published equations and tables, and with
  RTKLIB's ``nmf()``, to within 1.7e-15 relative (it was off by up to 1.2%).

  The error is the same for every antenna of a run, so it cancels in
  visibilities whenever the antennas' zenith hydrostatic delays are equal (an
  ``explicit`` delay, or ``saastamoinen`` on a flat array): those cubes differ
  from before at rounding level, by an amount that depends on the
  configuration. Measured as the largest difference over the largest
  amplitude, at 100 to 102 MHz on three antennas up to 1.2 km apart in
  height: with an ``explicit`` 2.3 m delay, 1.8e-15 for 2 sources over 2 s at
  30.7 deg S, 3.9e-16 and 7.1e-15 for 3000 sources over 12 h at 30.7 deg S and
  45 deg N, and 2.9e-14 for one source over 24 h at 45 deg N; with
  ``saastamoinen`` on a flat array, 2.0e-16 and 3.0e-16 for 3000 sources over
  12 h at 30.7 deg S and 52.9 deg N. With
  ``saastamoinen`` and antennas at different heights, a baseline's phase
  changes by ``2 pi nu (ZHD_p - ZHD_q) dm / c``. Measured with two antennas
  900 m apart in height at 30.72 deg S and 1073 m (0.583 mm apart in zenith
  delay), on 1 January 2025, for one source at 10.07 deg elevation: the
  cross-correlation phase changed by -4.412e-6 rad at 101 MHz, equal to that
  prediction to 1.4e-9 relative, with amplitudes and autocorrelations
  unchanged. Saastamoinen gives 0.646 mm of zenith delay per km of height,
  so the change reaches about 3.5e-4 rad per km of height difference at 150
  MHz and 3.3e-3 rad at 1.4 GHz, at 3 deg elevation near the poles.

- MALS DR2 (``load_mals()``, the default release; ``kind: mals``,
  ``kind: mals`` with ``release: dr2``, or ``kind: mals_dr2``) now loads only
  the rows the catalogue does not flag as false detections, loads each source
  and each piece of sky from one pointing, and gives each row its image's own
  reference frequency. The VizieR table ``J/A+A/690/A163/all`` (Wagenveld et
  al. 2024) has 971,980 rows, 58,122 of them flagged ``Real = false``. It
  lists a source once per pointing that detected it, and far from its centre
  an image lists a bright source as several rows 20-75 arcsec from where a
  nearer image lists it. Before, every row loaded as its own source with
  ``ref_freq`` 1284 MHz. The rows' ``RefFreq`` is 1270.421-1270.748 MHz, so
  that label was 1.04-1.07% too high.

  Measured with the real loader on the IDIA VizieR mirror
  (``vizier.idia.ac.za``) on 2026-11-21 (UTC); each cone gives the rows and
  flux loaded before, with only the ``Real`` rule, with only the repeat and
  coverage rules (``row_selection: all``), and with both (the new default),
  at ~1.27 GHz:

  - The audit's 0.15 deg cone at (RA, Dec) = (169.7877, -6.0254) deg, no flux
    limit: 33 rows (84.111 mJy) before; 31 (83.316 mJy) without the two
    flagged rows; 31 (52.679 mJy) without the two repeats, sources seen by
    pointings J111917.36-052707.9 and J111457.57-051721.4 0.63 and
    0.65 arcsec apart (31.432 mJy, 37% of the cone); 29 (51.884 mJy) now.
  - A 0.5 deg cone at the same centre, 1 mJy limit: 155 rows (2022.144 mJy)
    before; 145 (2003.233); 120 (1001.803); 110 (982.892 mJy) now. With no
    limit: 363 (2125.832), 338 (2097.106), 327 (1104.656), 302
    (1075.930 mJy).
  - A 0.5 deg cone at (349.4047, -42.2960) deg, where three pointings
    overlap, no limit: 1500 rows (11882.124 mJy) before; 1454 (11683.907);
    873 (3609.976); 858 (3605.454 mJy) now. In a 1 deg cone there: 4518
    (25633.952), 4340 (25024.220), 2824 (8552.743), 2747 (8434.557 mJy).
  - A 3 arcmin cone at (300.0355, -19.3605) deg on J2000-1921, the 927.298
    mJy central source of pointing J200008.58-192138.3, which
    J195302.23-203633.0 lists 124 arcmin from its own centre as three more
    rows (458.485, 176.632 and 106.880 mJy): 8 rows (1679.874 mJy) before,
    5 (937.876 mJy) now.
  - A 0.5 deg cone at (35.24079, -38.55068) deg, centred on J0220-3833, the
    1088.083 mJy multi-Gaussian central source of pointing
    J022057.85-383302.4 that J021231.86-382256.6 also lists as two rows 12.5
    and 15.7 arcsec away (884.701 and 721.947 mJy): 1947 rows (4117.253 mJy)
    before, 1891 (2041.593 mJy) now.
  - A 0.5 deg cone on the single pointing J000141.57-154040.6: 961 rows
    (2756.382 mJy) before, 945 (2734.558 mJy) now; no repeats.

  On the whole table (downloaded from the same mirror on 2026-11-25 UTC, no
  flux limit), 971,980 rows (7904.871 Jy) became 913,858 (7711.370 Jy) with
  the ``Real`` rule, 884,329 (7000.997 Jy) after the repeat rule and 882,046
  (6982.505 Jy) after the coverage rule; ``row_selection: all`` gives 937,653
  rows (7162.941 Jy) and ``real_within_1.1deg`` 761,183 (2628.240 Jy). The
  loader gives exactly these rows, also with the table shuffled.

  The frequency label alone changes a flux extrapolated with ``SpIndex`` by
  ``(RefFreq / 1284 MHz) ** SpIndex``. Over the 29 sources of the 0.15 deg
  audit cone, the 150 MHz flux with the 1284 MHz label is 1700.679 against
  1649.879 mJy (+3.08%); over the 0.5 deg cone at (349.7815, -42.1112) deg it
  is +7.57%, and over the 0.5 deg cone at (35.24079, -38.55068) deg +1.20%.

  The new ``row_selection`` option picks the rows: ``real`` (default,
  ``Real = true``), ``real_within_1.1deg`` (also ``DistPtg <= 66`` arcmin,
  the paper's own sample, Sect. 4.1) or ``all``. The paper flags sources
  within 10 restoring-beam major axes of a bright source with less than 5%
  of its peak flux density, "with 76% of false detections at S/N < 8"
  (Sect. 2.1.4), and removes them from its own sample (Sect. 4.1). The flag
  is a heuristic, so it is a default rather than a fixed rule.

  Two rules load each source and each piece of sky from one pointing. The
  paper gives none, so both were derived from the whole table:

  - *Repeats.* Rows of different pointings are one source within 8 arcsec,
    or, for a multi-Gaussian (``SCode = M``) row, within its fitted
    ``MajFWHM``; a group keeps the rows of the pointing whose detection is
    nearest its pointing centre (smallest ``DistPtg``). 23,011 cross-pointing
    pairs of single-Gaussian rows lie within 6 arcsec and 16 between 6 and
    10 arcsec, and two real single-Gaussian rows of one pointing are never
    closer than 8.33 arcsec. Beyond 6 arcsec, pairs within an ``M`` row's
    ``MajFWHM`` carry more repeat flux than chance alignments of distinct
    sources, estimated from same-pointing pairs (0.44 against 0.16 Jy at
    0.9-1.0 of the size), and pairs beyond it do not (0.63 against 0.78 Jy at
    1.0-1.25).
  - *Coverage.* A row the groups keep is then dropped when another pointing's
    3.3 x 3.3 deg image (6000 x 6000 pixels of 2 arcsec, Sect. 2) covers it
    with a nearer centre, unless that pointing has a row in its group or its
    ``sigma20`` is more than 5 times the row's own pointing's. Each
    ``Pointing`` name is its centre (it equals ``DistPtg`` to 0.74 arcsec on
    every row), and every row lies inside its own image's square, so the
    rule needs nothing outside the catalogue; the 391 names and each
    pointing's ``sigma20`` are packaged with the registry
    (``registry/mals_dr2_pointings.py``). This removes the far fragments
    that no match radius links: with every source code sized, 1.5 times the
    size, or a 10 arcsec radius, the repeat rule alone still leaves 8.205,
    8.272 and 9.370 Jy of them by the review's measure.
  - *Noise.* ``sigma20`` is "the rms value at 20% of the cumulative rms
    coverage, which is also stored in the sigma_20 column of the catalogue"
    (Sect. 2.2), from the rms map of each primary-beam-corrected wideband
    image within 1.1 deg of its centre, in uJy/beam (Table B.1); one value
    per pointing, 11.61-384.72, median 26.07. DR1's ``sigma20`` (the same
    statistic of single-window images, a median 2.5 and 2.0 times higher in
    SPW2 and SPW9) is not used. Without the condition, J124448.99-044610.2
    (384.72, 15 times the median) claimed sky it lists nothing in from its
    quieter neighbours: 58 rows (1.376 Jy) of the 663 (7.448 Jy) the rule
    dropped where the claiming pointing lists nothing within 100 arcsec, and
    of the 325 of those above 3 mJy, 69 have an NVSS or SUMSS source within
    30 arcsec (2.047 Jy at their MALS reading, 0.963 Jy by the survey).
    Every ratio from 3.5087 up to (not including) 10.7933 gives the same sky
    (``real``): 61 rows (1.431 Jy) come back, all in sky
    J124448.99-044610.2 claimed, 48 above 3 mJy, 34 of them with an NVSS
    source within 30 arcsec (1.161 Jy, 0.599 Jy by NVSS); 5 is used. Both
    ends are ratios of two pointings' ``sigma20``, and a pointing exactly at
    the ratio claims. 3 also gives back one 11.7 mJy row SUMSS does not
    list; 2 and 1.5 give back 136 and 337 rows with 0.336 and 1.173 Jy of
    them fragments. From 10.7933 only the 15 rows (0.489 Jy) of
    J124604.15-073047.4 come back, and from 11.4141 none (2.5 deg cone
    about J124448.99-044610.2, CfA, 2026-12-02). Corrected: this entry said
    "3.5 to 10.8" and "above 10.8 nothing comes back".
  - *Choice of detection.* A detection's flux grows with its distance from
    its own pointing centre. Over groups of one row in each of two pointings
    whose nearer detection is within 45 arcmin of its centre (no S/N cut),
    the farther detection reads a median 1.21 times the nearer one at 45-60
    arcmin, 1.52 at 75-90 and 1.86 at 120-145 arcmin. In the 83 groups with
    exactly one detection within 2 arcmin of its own pointing centre, the
    smallest ``e_FluxTot`` would pick another detection in 7; ``e_FluxTot``
    scales with the flux itself, so it favours the lower reading.

  Residual double counting, measured two ways that do not use the rules:

  - *Fragment measure*: a loaded row counts when a pointing whose centre is
    nearer to it lists a brighter row within 100 arcsec but none within the
    match radius. After the repeat rule alone it finds 1,442 rows (10.695
    Jy, 0.153%), worst cones 48.0 / 32.2 / 15.0%; with the coverage rule
    and no noise condition none; with the condition 3
    rows (0.054 Jy, 0.001% of the loaded flux), worst cones 21.6% (0.25
    deg), 3.9% (0.5 deg) and 1.1% (1 deg) at (191.61, -4.25) deg, where
    J125203.09-040638.5 lists a source J124448.99-044610.2 keeps (159.1
    mJy) also as three rows 37-71 arcsec away (54.3 mJy) that
    J124448.99-044610.2 does not list. ``all``: 18 rows (0.131 Jy) in the
    same sky; ``real_within_1.1deg``: none.
  - *Listing measure* (no centres, no links): at each bright position
    (loaded rows of at least 20 mJy, brightest first, none within 180
    arcsec of another), the loaded flux within 90 arcsec above the most any
    single pointing lists there. 4.057 Jy after the repeat rule alone;
    0.073 Jy at 3 positions (0.001%) now, the same with or without the noise
    condition; worst cones 19.98 / 11.10 / 3.08%
    at (312.0790, -17.0193) deg, three rows (70.5 mJy) of
    J204737.66-184141.6 100 arcmin from its centre beside a 220.9 mJy row
    of J204439.43-182852.2. ``all``: 0.081 Jy; ``real_within_1.1deg``:
    below 0.0001 Jy.

  What the coverage rule can lose: of the 2,283 real rows (18.492 Jy) it
  removes, 605 (6.072 Jy) lie where no claiming pointing lists a row within
  100 arcsec. Of the 280 of them above 3 mJy, 35 have an NVSS (SUMSS south
  of -40 deg) source within 30 arcsec (0.886 Jy at their MALS reading,
  0.365 Jy by the survey): 8%, 16% and 19% at 3-10, 10-50 and above 50 mJy,
  against 39%, 79% and 96% of loaded rows of matched flux and ``DistPtg``.
  Where the nearest pointing lists a source only as a ``Real = false`` row,
  ``real`` drops the farther detections too. ``real_within_1.1deg``
  instead leaves out 110,036 real rows (4055.971 Jy) that no other
  pointing's image covers.

  The flux limit is applied by VizieR to each detection before the rules.
  Where a source's nearer detection is below it, usually nothing loads, as
  when the unlimited load is cut at the limit (4 of 1,187 such groups load
  another pointing's detection at 5 mJy). Against the unlimited ``real``
  load cut at the same limit, a load at 1 mJy has the same rows, one at
  5 mJy 6 rows (0.057 Jy) more and 1 (0.037 Jy) fewer, and one at 100 mJy
  2 rows (0.216 Jy) more and none fewer (whole table, CfA, 2026-12-02). A
  region usually loads the rows a larger cone loads inside it (1,920 loads of
  cones, boxes and unions in 40
  one-degree cones, three selections, 0 and 10 mJy: no differing row), but
  when a region's edge passes between a source's detections the one inside
  can load alone: 73 rows (3.094 Jy) on the whole ``real`` table, 59 of
  them because of the noise condition, and 11 loaded rows (0.084 Jy) drop
  when a region holds them without the group's detection from a nearer
  pointing.

  A load left empty by these rules still gives exactly one warning, which
  now says so: "each of the N fetched row(s) that passed the flux limit,
  row rules and region was dropped as a repeat of a detection kept from
  another 'Pointing' or as sky that a 'Pointing' with a nearer centre
  covers". Before, it said that no row passed the flux limit, row rules
  and region (for example for a ``max_rows`` load whose only rows a nearer
  pointing claims); that wording is now kept for loads where none did. The
  same holds for ``mals_dr1``.

  Each row's ``ref_freq`` is its ``RefFreq``. The model reference frequency,
  the nominal frequency of the flux limit and the provenance
  ``flux_completeness_freq_hz`` are the paper's central frequency, 1270 MHz,
  and ``provenance.notes`` names the selection. A config ``row_selection``
  that belongs to the other release (``spw2`` / ``spw9`` with ``kind:
  mals_dr2``, ``real`` / ``all`` with ``kind: mals_dr1``) is now rejected when
  the configuration is read, naming only that release's selections; before,
  ``kind: mals_dr2`` with ``spw2`` passed validation and failed at setup.
  ``VizierRowRule`` gains ``max_value`` (an upper bound, sent as
  ``<=value``), ``VizierRepeatDetections`` gains ``image_centres`` and
  ``image_half_side_arcsec`` (the coverage rule), and the loader asks VizieR
  for each column once. No other catalogue's request or result changes:
  228 requests over every other VizieR registry key were compared offline,
  and ``mals_dr1`` (both windows) and ``vlass`` (all three selections) live.

  **Breaking:** MALS DR2 skies have fewer sources and different reference
  frequencies. Reload them and rerun their simulations.

- MALS DR1 (``load_mals(release="dr1")``, ``kind: mals_dr1``, or
  ``kind: mals`` with ``release: dr1``) now loads one spectral window, each
  row at its catalogued frequency, and takes each source and each piece of
  sky from one pointing. The VizieR table
  ``J/ApJS/270/33/catalog`` (Deka et al. 2024) holds both the SPW2
  catalogue (1006.0 MHz) and the SPW9 catalogue (1380.9 MHz), their rows
  interleaved in record order (164 runs of one window; remeasured on CfA on
  2026-12-02), and each lists a source once per pointing that detected it.
  Before, every row loaded as its own source with ``ref_freq`` 1200 MHz. That
  label is 19.3% above every SPW2 row's ``Freq`` (1005.88-1006.14 MHz) and
  13.1% below every SPW9 row's
  (1380.75-1381.11 MHz).

  Measured with the loader on the whole DR1 table (735,646 rows, downloaded
  from the IDIA VizieR mirror on 2026-11-25 UTC), each cone answered with
  the rows VizieR serves for it, no flux limit unless stated; "before" is
  every row of the cone, as the unfixed loader loaded it:

  - In the audit's 10 arcsec cone at (RA, Dec) = (169.7877, -6.0254) deg, one
    source loaded as 3 sources, 45.801 mJy in all. Those were two SPW2
    detections from two pointings, 0.27 arcsec apart (17.660 and 14.784 mJy),
    and an SPW9 detection (13.357 mJy). It now loads once: 17.660 mJy at
    1006.07 MHz, or 13.357 mJy at 1381.01 MHz with ``row_selection: spw9``.
  - In a 30 arcmin cone at the same centre, where two pointings overlap,
    290 rows (2304.046 mJy) were loaded. SPW2 now loads 136 sources
    (1013.748 mJy): the SPW9 rows are gone, and so are 41 of the 177 SPW2
    rows, carrying 464.164 mJy, 31.4% of the SPW2 flux. ``spw9`` loads
    106 sources (742.222 mJy), dropping 7 repeats (83.912 mJy, 10.2%). With a
    1 mJy flux limit the counts are 229 rows (2263.463 mJy) before and 99
    (988.804 mJy) or 84 (728.332 mJy) after.
  - In a 45 arcmin cone at (349.7983, -42.3710) deg, where three pointings
    overlap, 2774 rows (21283.312 mJy) became 1022 (5577.293 mJy, SPW2) or
    692 (4354.160 mJy, SPW9). In a 30 arcmin cone at (349.4047, -42.2960) deg
    it was 1244 rows (17425.231 mJy), now 431 (4492.577 mJy) or 307
    (3541.866 mJy). The brightest repeat there is J2319-4206, the central
    source of pointing J231907.55-420640.5. It is an extended source also
    detected by J231915.61-423750.4: 1437.323 and 1118.722 mJy 15.3 arcsec
    apart in SPW2, and 1124.185 and 969.179 mJy 9.7 arcsec apart in SPW9;
    the first of each pair is loaded. A 138.930 mJy SPW9 fragment of it
    that J231915.61-423750.4 lists 33.2 arcmin from its centre, which no
    match radius links, is no longer loaded.
  - In a 15 arcmin cone at (298.7953, -19.4380) deg, 138 rows (6376.565 mJy)
    became 57 (1555.625 mJy, SPW2) or 48 (1272.438 mJy, SPW9). J1955-1926 is
    1373.441 mJy in J195243.90-193623.7; J195302.23-203633.0, 77 arcmin from
    its own centre, lists five fragments of it 64.6-95.1 arcsec away
    (484.646, 46.106, 21.071, 19.913 and 19.312 mJy, 591.048 mJy in all),
    which loaded beside it until this release and no longer do. Loaded live
    from the IDIA mirror the same day, the cone gives the same 57 and 48
    sources (65 and 48 before the coverage rule).
  - Inside the single pointing J095123.18-325554.8 (45 arcmin cone at
    (147.8466, -32.9319) deg), 1833 rows became 1124 (SPW2) or 709 (SPW9),
    with no repeats.

  The frequency label alone changes a flux extrapolated with a spectral index
  by ``(Freq / 1200 MHz) ** alpha`` at every frequency. That is +13.1% for an
  SPW2 row and -9.4% for an SPW9 row at ``alpha = -0.7``. It does not touch
  rows without ``SpMALS``, which keep the default index 0. Over the 136 SPW2
  sources of the 30 arcmin cone at (169.7877, -6.0254) deg, the 150 MHz flux
  was 13.73% too high under the old label (3286.410 against 2889.627 mJy).
  Over its 106 SPW9 sources, it was 10.12% too low (2328.781 against
  2590.937 mJy).

  The new ``row_selection`` option picks the window: ``spw2`` (default) or
  ``spw9``. Each window has its own repeat rule
  (``VIZIER_POINT_CATALOGS["mals_dr1"].row_selections[w].repeat_detections``):

  - *Repeats.* Two rows of different pointings are taken as repeats when
    they are within 6 arcsec, or, for a multi-Gaussian (``Scode = M``) row,
    within half its fitted ``MajFWHM``. The 6 arcsec radius is the paper's
    SPW2-SPW9 match radius and the half major axis is its rule for
    ``M``-type sources (Deka et al. 2024, Sect. 5). Rows linked directly or
    through other rows form a group. A group keeps the rows of the pointing
    whose detection is nearest its pointing centre, with ties broken by
    pointing name, so the result does not depend on row order.
  - *Coverage.* Far from its centre an image lists a bright source as
    several rows tens of arcseconds from where a nearer image lists it, and
    no match radius links them. A row the groups keep is now dropped when
    another pointing's image in the same window covers it and that
    pointing's centre is nearer, unless that pointing has a row in its group
    or its ``sigma20`` is more than 3 times the row's own pointing's. DR1's
    images end where the primary-beam correction stops: "we adopted a cut
    off value of 0.05 which resulted in primary beam corrected SPW9 and SPW2
    images of extent ~1.92 deg and ~2.73 deg in diameter, respectively"
    (Sect. 3.2), inside the 6k x 6k images of 2 arcsec pixels ("a span of
    3.3 deg", Sect. 2). On the whole table the rows of every pointing fill
    the same ellipse in its SIN plane, longer north-south than east-west:
    81.99 x 85.76 arcmin (SPW2) and 57.74 x 60.28 arcmin (SPW9) semi-axes,
    east x north, the smallest such ellipse holding every row of the window;
    the footprint used is that ellipse rounded up to the arcsecond, 4920 x
    5146 arcsec (82.00 x 85.77 arcmin) and 3465 x 3618 arcsec (57.75 x
    60.30 arcmin). Its east-west axes
    are the paper's diameters; the rows end at ``SepPtg`` 85.75 and 60.25
    arcmin, not at a circular cut. Each ``Pointing`` name is its centre
    (``tablea1`` note G1; on every row it equals ``SepPtg`` to 1.01 arcsec),
    and the 391 names of ``J/ApJS/270/33/tablea1`` and each pointing's
    ``sigma20`` in each window (one value per pointing and window on every
    row) are packaged with the registry (``registry/mals_dr1_pointings.py``),
    so the rule does not depend on which pointings have rows in a region.

  The whole table (no flux limit) shows what this keeps and leaves. The
  repeat rule alone keeps 478,591 of 495,325 SPW2 rows (3987.445 Jy) and
  235,008 of 240,321 SPW9 rows (1683.510 Jy); the coverage rule then drops
  1,465 SPW2 rows (6.523 Jy) and 516 SPW9 rows (1.316 Jy), leaving 477,126
  (3980.923 Jy) and 234,492 (1682.194 Jy). The loader gives exactly these
  rows, also with the table shuffled. Two measures of what is still loaded
  twice:

  - *Fragment measure* (the DR2 review's): a loaded row whose nearest other
    pointing centre is at least 5 arcmin nearer than its own (and within the
    window's largest ``SepPtg``), where that pointing lists a brighter row
    within 100 arcsec but none within 6 arcsec. Before the coverage rule it
    finds 495 SPW2 rows (3.529 Jy), worst 0.25 / 0.5 / 1 deg cones 27.6 /
    24.2 / 17.9% of the loaded flux, and 128 SPW9 rows (0.478 Jy), 21.9 /
    8.9 / 4.1%. Now it finds 23 SPW2 rows (0.119 Jy, 0.003%), worst cones
    6.1% at (191.7261, -4.5885), 1.9% at (298.8686, -20.3740) and 0.9% at
    (339.3338, -14.6273) deg, and no SPW9 row.
  - *Listing measure* (no centres, no links): at each bright position (rows
    of at least 20 mJy, greedily taken brightest first, none within 90 arcsec
    of another), the loaded flux within 90 arcsec minus the most any single
    pointing lists there. Before: 1.120 Jy in SPW2 (0.028%), worst cones
    19.2 / 9.9 / 3.7%, and 0.373 Jy in SPW9 (0.022%), 14.1 / 8.7 / 2.4%.
    Now: 0.059 Jy at 7 SPW2 positions (0.001%), worst cones 6.1% at
    (191.7299, -4.5949) and 1.0 / 0.4% at (339.5617, -14.1047) deg, and
    0.013 Jy at one SPW9 position (0.001%), 1.1 / 0.4 / 0.2% at (349.5976,
    -42.3691) deg.

  Every SPW2 worst cone lies 22-56 arcmin from one of the pointings Deka et
  al. flag for problematic SPW2 images (J124448.99-044610.2,
  J195302.23-203633.0, J223826.48-134422.6): what is left is what the noise
  condition lets through. Real sky the coverage rule can lose: 588 SPW2 rows
  (1.469 Jy) and 238 SPW9 rows (0.505 Jy) it drops have no row of the
  claiming pointing within 100 arcsec. Every one of them of at least 3 mJy
  was looked up in NVSS (SUMSS south of -40 deg) through the IDIA mirror: 5
  of 65 SPW2 rows (25.2 mJy at their MALS reading, 14.8 mJy by the survey)
  and 4 of 32 SPW9 rows (32.6 and 13.3 mJy) have a survey source within
  30 arcsec, against 59%, 93% and 100% of loaded SPW2 rows of matched flux
  and ``SepPtg`` at 3-10, 10-50 and above 50 mJy (70%, 100% and 100% in
  SPW9). None of the 8 above 50 mJy
  (701.2 mJy) has one within 60 arcsec; below 3 mJy (729 rows, 0.607 Jy)
  NVSS is too shallow to tell. The rest of what the rule drops, 877 SPW2
  rows (5.054 Jy) and 278 SPW9 rows (0.811 Jy), is listed by the claiming
  pointing within 100 arcsec.

  Without the noise condition the measures above reach zero, but the rule
  drops 1,919 SPW2 rows (9.889 Jy), and 171 rows of at least 3 mJy
  (2.863 Jy) that a pointing more than 3 times noisier claims without
  listing them include 124 with a survey source (2.641 Jy at their MALS
  reading, 1.559 Jy by the survey), most under J223826.48-134422.6 (SPW2
  ``sigma20`` 2529.75 uJy/beam, 38.6 times the median) and
  J002546.66-124725.2 (921.12). The ratio 3 is a judgement: 2 leaves 44 SPW2
  fragment rows (0.205 Jy, worst 0.25 deg cone 19.9%) and loses 509 rows
  (1.343 Jy) to claims, 5 leaves 19 (0.110 Jy, 6.1%) and loses 609 (1.501
  Jy). In SPW9 the condition changes one row. Groups are still kept from the
  nearest detection whatever its noise: 156 SPW2 groups (7.026 Jy kept) keep
  a pointing more than 3 times noisier than another of their pointings,
  whose detections total 6.903 Jy; in 38 of the 56 with a survey flux the
  quieter reading is the nearer one to it.

  Each row's ``ref_freq`` is its ``Freq``. The model reference frequency,
  the flux limit and the provenance ``flux_completeness_freq_hz`` are at the
  window's nominal frequency, and ``provenance.notes`` names the window.
  ``SpMALS``, the index from TGSS ADR1 at 147 MHz to the row's own flux at
  its own ``Freq``, is now consistent with the frequency it is applied from.
  The flux limit is applied by VizieR to each detection before the rules.
  Where a source's nearer detection is below it, that pointing still covers
  the sky there, so usually nothing loads, as when the unlimited load is cut
  at the limit; only rarely does another pointing's detection load (5 rows
  of 325 such groups at 5 mJy in SPW2). A region usually loads the rows a
  larger cone loads inside it (1,200 sub-regions, cones, boxes and unions at
  flux limits 0 and 10 mJy in both windows, of 120 one-degree cones gave no
  differing row), but not exactly: when a region's edge passes between a
  source's detections a few arcseconds apart, the detection inside it can
  load alone. On the whole table this can happen to 169 rows (7.45 Jy; 164
  SPW2, 5 SPW9), 159 of them because of the noise condition, and 8 loaded
  rows (0.02 Jy) drop when a region holds them without the group's
  detection from a nearer pointing.

  The registry gains ``VizierCatalogEntry.freq_col``,
  ``VizierRowSelection.freq_mhz``, ``VizierCatalogEntry.repeat_detections``
  and ``VizierRowSelection.repeat_detections`` (``VizierRepeatDetections``,
  with an optional size rule, an elliptical footprint
  ``image_semi_axes_arcsec`` and a noise condition ``image_noise`` /
  ``claim_noise_ratio``), and single-value text ``VizierRowRule`` values.
  Text rule values now compare equal whether VizieR's parser returns them
  as text or as bytes. No other catalogue's request or result changes:
  80 offline cases over every other VizieR registry key (each selection, a
  cone and a ``max_rows`` load, two flux limits) are identical, and
  ``mals_dr2`` (all three selections) and ``vlass`` (all three) were
  checked live to give identical sources.

  **Breaking:** MALS DR1 skies have fewer sources and different reference
  frequencies. Reload them and rerun their simulations.

  **Breaking:** for every VizieR catalogue, an answer whose rows all fail the
  row rules sent with it now raises instead of giving an empty model with a
  warning. Such an answer means the server did not apply the rules, or a
  column's values or type changed, so it cannot show that the selection is
  empty. A server that applies the rules never sends such rows, so ordinary
  loads are unchanged.

- ``skyh5_multifile`` now reads each file's ``Header/freq_array`` in the unit
  stored in its ``unit`` attribute and converts it to hertz. Before, it took
  the raw number and assumed hertz. pyradiosky writes ``freq_array`` in
  whatever unit the writer used, so a file written in MHz loaded at
  150 Hz instead of 150 MHz, and its ``Jy/sr`` HEALPix maps came out about
  ``1e12`` too hot in kelvin. Point-source spectra, the reference channel and
  the ``frequencies=`` cross-check had the same frequency error. Only files
  written in hertz were correct. Frequencies now match ``pyradiosky_file`` on
  the same file bit for bit. Reload any ``skyh5_multifile`` set written in a
  non-hertz unit and rerun its simulations.

  **Breaking:** following pyradiosky's own reader, a ``freq_array`` without
  a ``unit`` attribute, with an unparseable unit, or with a unit that cannot
  be converted to hertz now raises ``ValueError``. The loader no longer
  assumes hertz.

- ``skyh5_multifile`` and ``pyradiosky_file`` now convert a HEALPix file
  stored in Jy/sr (with or without a prefix) to kelvin through one shared
  conversion. For ``spectral_type='full'`` files loaded on the file's own
  channels they now give bit-identical values in every sky pixel and Stokes
  plane; a ``'subband'`` file can still differ, because ``pyradiosky_file``
  interpolates it to its own channel centres. Before, ``pyradiosky_file`` used
  pyradiosky's ``jansky_to_kelvin`` and ``skyh5_multifile`` RadioSim's own
  closed form, which round differently: over 71680 pixel values per unit 47605
  values differed in Jy/sr and 50001 in mJy/sr, by at most 5 and 6 ulp and
  7.1e-16 and 8.5e-16 relative. The largest difference over the nine units
  measured was 7 ulp and 8.9e-16 relative, in kJy/sr. The sample, drawn for
  each unit (Jy/sr, its m, u, k, M and G prefixes, Jy/deg2, Jy/arcsec2 and
  W/(m2 Hz sr)) from a new ``default_rng(23)`` started for that unit, so that
  every unit gets the same values: for NSIDE 4 then 8, RING then
  NESTED, all ``n`` pixels then every third, the values
  ``lognormal(0, 3, (4, 7, n))`` with Q, U and V then multiplied by
  ``choice([-1, 1])``, in channels at 50, 100, 123.456789, 150, 187.123456789,
  408 and 1420.40575 MHz, stored and loaded as float64 (``precise``).

  The shared conversion evaluates one factor per channel, unit prefix included,
  in exact rational arithmetic, rounds it once and multiplies it into the
  stored values. For a unit that is a power of ten times Jy/sr the result is
  within 1.5 ulp of the exact Rayleigh-Jeans value. Against that exact value,
  over 100000 Jy/sr values (2000 frequencies from 10 MHz to 100 GHz, half of
  them uniform up to 50 GHz, a quarter log-uniform and a quarter on a 1 kHz grid
  from 10 MHz to 1.5 GHz, seeds 2223 and 9, 50 values of signed
  ``lognormal(0, 6)`` each), the error is at most 1.44 ulp with a mean of
  0.35 ulp. pyradiosky's route is at most 5.61 ulp off with a mean of 1.03 ulp,
  and the closed form at most 3.78 ulp with a mean of 0.66 ulp.

  Kelvin values of Jy/sr files change in both loaders by that rounding
  difference. In float64 maps (the ``precise`` and ``ultra`` presets) the change
  is at most 6 ulp and 7.7e-16 relative in ``pyradiosky_file`` and 5 ulp and
  6.7e-16 relative in ``skyh5_multifile`` over the 71680-value sample above. A
  float32 map (``standard`` and ``fast``) can move too, by one float32 ulp, in
  the rare pixels whose kelvin value lies within the rounding difference of a
  float32 rounding midpoint: a file built from such values moved in up to 384 of
  384 pixels in either loader, and none of 2e7 random ``lognormal(0, 3)`` values
  at 150 MHz did. All 864 Jy/sr loads tried under these two presets were
  bit-identical to the previous version, as were all 1872 loads of files stored
  in a temperature unit. ``pyradiosky_file`` no longer matches pyradiosky's
  ``jansky_to_kelvin`` bit for bit.

- ``skyh5_multifile`` now refuses a ``spectral_type`` ``'flat'`` or
  ``'spectral_index'`` file with a ``ValueError`` that names the file and its
  spectral type, wherever it stands in the set. pyradiosky writes no
  ``Header/freq_array`` for a ``'spectral_index'`` sky, nor for a ``'flat'``
  sky that was given none, so the loader raised a bare ``KeyError`` on such a
  file before it reached its own message. A ``'full'`` or ``'subband'`` file
  whose ``Header/freq_array`` is missing also raises a ``ValueError`` that
  names the file and the missing entry instead of a ``KeyError``. A set that has
  such a file and another fault as well (mixed ``component_type`` or
  ``spectral_type``, more than one frequency in a file) is now refused for the
  former.

- ``skyh5_multifile`` now places every stored HEALPix row at the pixel its
  ``Header/hpx_inds`` entry names. Before, a full-sky file loaded without a
  ``region`` ignored ``hpx_inds`` and assumed the rows were in
  ``arange(npix)`` order (a NESTED file was then reordered to RING on that
  same assumption), so a file whose ``hpx_inds`` is a permutation of all
  pixels loaded with no warning and with every row whose ``hpx_inds`` entry
  differs from its row number at the wrong pixel. Sparse files and loads with
  a ``region`` already placed the rows of a valid ``hpx_inds`` correctly. Such
  a full-sky file now loads as an ordered dense RING map with the same value
  in every sky pixel as ``pyradiosky_file`` gives for the same file
  (bit-identical for a ``spectral_type='full'`` file stored in K or in Jy/sr and
  loaded on its own channels; ``pyradiosky_file`` keeps a NESTED file's
  ordering); files already in ``arange`` order load bit-identically to before.
  Reload any full-sky ``skyh5_multifile`` set whose ``hpx_inds`` is not in
  ascending order and rerun its simulations.

  **Breaking:** ``hpx_inds`` is now validated for every file before data are
  read. A non-integer, non-1-D or empty array, an entry outside
  ``[0, 12 * nside**2)``, or a repeated entry raises ``ValueError``; a
  full-length array must therefore be a permutation of the pixel grid. A
  ``Data/stokes`` component count that differs from the ``hpx_inds`` length
  also raises. Before, a full-sky load without a ``region`` silently accepted
  a full-length ``hpx_inds`` that was non-integer, non-1-D, out of range or
  repeated; sparse and ``region`` loads truncated non-integer entries; and a
  file with no pixels and no Stokes components loaded as an empty map. Sparse
  and ``region`` loads already rejected a non-1-D or repeated ``hpx_inds``,
  and every load already rejected a component-count mismatch with an
  otherwise valid ``hpx_inds``, but without naming the file.

- ``pyradiosky_file`` now returns the right map for every frequency of a
  HEALPix file whose channels are not stored in ascending frequency order. It
  sorts the file's channels first, reordering every per-channel array
  (``stokes``, so I, Q, U and V together, and ``freq_array``,
  ``freq_edge_array``, ``stokes_error``, ``beam_amp`` and
  ``frame_coherency``) by one stable permutation, and only then selects
  channels. Before, a ``spectral_type='full'`` file loaded with explicit
  ``frequencies`` went through pyradiosky's ``at_frequencies``, which picks
  the matching channels in the file's stored order but labels them in the
  requested (ascending) order. A file stored as [150, 100, 200] MHz and asked
  for [100, 150, 200] MHz therefore returned the 150 MHz map labelled
  100 MHz and the 100 MHz map labelled 150 MHz, with no warning. Every
  config-driven run passes explicit frequencies, so YAML runs of such files
  were affected. A request whose channels happened to appear in the file in
  ascending order, ``subband`` files (interpolated, and already correct with
  explicit frequencies), point-source files (whose spectrum was already
  sorted) and ascending files were not affected. Ascending files load
  bit-identically to before, and an unsorted file now gives visibilities
  bit-identical to the same sky stored in ascending order. Reload any
  non-ascending ``full`` HEALPix skyh5 file and rerun its simulations.

  The path without explicit ``frequencies`` used to reject a non-ascending
  ``full`` or ``subband`` file ("must be strictly ascending"); it now uses
  the file's channels in ascending order, so both paths agree.

  **Breaking:** a HEALPix file that stores two channels at the same
  frequency now raises ``ValueError`` naming the duplicated frequency,
  whatever frequencies are requested. Before, the outcome depended on the
  request: with explicit frequencies, a misleading "requested frequencies are
  not present" error for ``full``, a scipy "Expect x to not have
  duplicates" error for ``subband``, or, for ``full``, a silent load when the
  request did not include the duplicated frequency; without them, the
  "must be strictly ascending" error.

- ``pyradiosky_file`` and ``skyh5_multifile`` (and ``load_skyh5`` on a file
  not written by RadioSim) now honour the coordinate frame of a point-source
  file. Positions are transformed to ICRS with astropy, using the ``equinox``
  and ``obstime`` the file stores, and Stokes Q/U are rotated from the file
  frame's North/East basis into the ICRS basis by twice the exact
  position-angle offset at each source; I and V are unchanged. Before, both
  loaders read the file frame's longitude and latitude as ICRS right
  ascension and declination and kept Q/U in the file's basis, with no
  warning. Over 720 longitudes, 0.5 deg apart, at one declination, in the
  file's frame: an FK4 or FK5-B1950 file was mispositioned by a median of 2412
  arcsec (0.67 deg) at declination 0, at most 2515 arcsec, and of 1275 arcsec
  at -70 deg, and its Q + iU was wrong by up to 9.7e-3 of the polarized flux at
  declination 0, 2.8e-2 at -70 deg and 0.11 at 85 deg; an FK5-J2000 file was
  off by at most 0.032 arcsec, with a basis error of up to 1.1e-7 rad at
  declination 0, 3.1e-7 rad at -70 deg and 1.2e-6 rad at 85 deg (Q + iU is wrong
  by twice that angle). Any other frame
  with ``ra``/``dec`` components (CIRS, GCRS, ...) was likewise read as ICRS,
  and the ``region`` filter selected on the misread positions. A file in a
  frame whose components are not named ``ra``/``dec`` (Galactic,
  Supergalactic, the ecliptic frames, ...) failed with a raw
  ``AttributeError``. ICRS files load bit-identically to before. Reload any
  non-ICRS point file and rerun its simulations. See
  :ref:`point-file-frames` in the sky-model guide.

  **Breaking:** a linearly polarized point file in a frame without an exact
  tangent-basis rotation (any frame other than ICRS, FK5, FK4, FK4NoETerms,
  Galactic, Supergalactic and the barycentric ecliptic frames
  BarycentricMeanEcliptic, BarycentricTrueEcliptic and
  CustomBarycentricEcliptic: for example
  CIRS or GCRS), a time-dependent frame stored without an ``obstime``, and a
  frame astropy cannot transform to ICRS now raise
  ``UnsupportedPointFrameError`` (a ``ValueError``) naming the file and its
  frame; an unpolarized file in such a frame loads at its ICRS positions.
  ``skyh5_multifile`` now also rejects a set whose files store different
  frames, which it used to accept when their longitude and latitude values
  matched.

- The ``bbs`` loader now reads ``RotationMeasure`` polarization as DP3 does
  (makesourcedb ``SkymodelToSourceDB.cc``, ``PointSource::stokes``): at every
  frequency ``Q + iU = I(nu) p exp(2i (chi0 + RM lambda**2))``, with ``chi0``
  the angle at ``lambda = 0``. Before, three things were wrong.
  ``PolarizedFraction`` + ``PolarizationAngle`` rows took the angle in degrees
  and as the angle at ``ReferenceFrequency`` ``nu0``, then rotated by
  ``RM (lambda**2 - lambda0**2)``, so the angle was off by ``RM lambda0**2``
  (7.99 rad or 457.7 deg, which is 97.7 deg modulo 180 deg, for RM = 2 rad/m**2
  at 150 MHz) plus the degree misreading. Measured against DP3's formula over
  100-240 MHz with ``|P|`` = 5 Jy at ``nu0``:
  ``PolarizationAngle=0``, RM = 2 gave a Q/U error of 9.91 Jy at ``nu0``
  (1.98 ``|P|``); the degree misreading alone (RM = 0) gave 0.98 ``|P|`` for
  ``PolarizationAngle=pi/6``, and at most 1.85 ``|P|`` over the angles 0.2, 0.9,
  1.1, 2.0, 3.5 and -0.6 rad (the largest at 2.0 rad); together, for
  ``PolarizationAngle=pi/6``, RM = 2, up to 1.59 ``|P|``. ``ReferenceWavelength``
  was never read, so ``Q``/``U`` given at ``lambda_ref`` were taken to be at
  ``c / nu0``, with the angle off by ``RM (lambda_ref**2 - lambda0**2)`` and
  the polarized fraction referenced to I at ``nu0`` instead of at
  ``c / lambda_ref``: for ``lambda_ref`` = 2.5 m, RM = -3, ``nu0`` = 150 MHz,
  spectral index -0.7, the error was up to 1.02 ``|P|``. Rows now match DP3 to
  float64 rounding (at most 1.2e-14 of ``|P|`` in the regression cases).
  ``Q``/``U`` + ``RotationMeasure`` rows without a ``ReferenceWavelength``
  already agreed with DP3 and load bit-identically to before, as do rows with
  no polarization fields, rows with ``Q``/``U`` and no ``RotationMeasure``,
  and files without a format line. Reload any BBS file that uses
  ``PolarizedFraction``/``PolarizationAngle`` or ``ReferenceWavelength`` and
  rerun its simulations. See :ref:`bbs-polarization` in the sky-model guide.

  **Breaking:** ``PolarizationAngle`` is now in radians at ``lambda = 0``
  (DP3's unit and reference); it was degrees at ``nu0``. A file written for
  the old reading must have its angles converted to
  ``deg2rad(angle) - RM * (c / nu0)**2``. On a source row, these combinations,
  which DP3 rejects, now raise ``ValueError`` naming the source and the fields
  (patch rows are skipped before the check, so a ``RotationMeasure`` default on
  the format line loads with patch rows where DP3 rejects them):
  ``PolarizedFraction``, ``PolarizationAngle`` or ``ReferenceWavelength``
  without ``RotationMeasure``; a ``RotationMeasure`` with neither ``Q`` and
  ``U`` nor ``PolarizedFraction`` and ``PolarizationAngle`` (including a
  ``RotationMeasure`` default on the format line for an unpolarized row);
  only one of ``Q`` and ``U``; ``Q``/``U`` together with
  ``PolarizedFraction``/``PolarizationAngle``; only one of
  ``PolarizedFraction`` and ``PolarizationAngle``; ``PolarizationAngle``
  with a nonzero ``ReferenceWavelength``; ``Q``/``U`` + ``RotationMeasure``
  with neither ``ReferenceFrequency`` nor ``ReferenceWavelength``; and a
  non-positive ``ReferenceWavelength`` with a ``SpectralIndex``. These are
  checked before a row is dropped for its Stokes I. Before, all of them
  loaded silently. Two combinations DP3 accepts are also rejected, because
  RadioSim stores Q/U at ``nu0`` and cannot represent them: a nonzero
  ``RotationMeasure`` (or a ``SpectralIndex`` with ``ReferenceWavelength``) on
  a row with no ``ReferenceFrequency``, and a polarized row whose Stokes I at
  ``nu0`` is 0 (possible only with ``LogarithmicSI=false``). A file that
  ``write_bbs`` wrote from a model with a nonzero rotation measure and
  Q = U = 0 everywhere has a ``RotationMeasure`` column without ``Q`` and
  ``U``, and is rejected too; write it again (the ``write_bbs`` entry at the
  top of this section).

- Catalogue-guided ``subtract_bright_sources`` now transforms the
  catalogue's ICRS positions into the map's ``coordinate_frame`` before
  projecting them onto pixels. Before, RA/Dec were read as the map's
  longitude and latitude whatever its frame, so on a Galactic map each source
  was searched for at ``(l, b) = (RA, Dec)``, the ICRS-to-Galactic rotation of
  121.457 deg away from its true position: correct only on the axis, and a
  median 98.13 deg off over the sphere (``2 asin(sin(121.457/2 deg) sqrt(3)/2)``). The source was left in the map, yet the result
  still declared ``source_subtraction=ABOVE_THRESHOLD``, so the disjointness
  check in ``prepare_sky_model`` accepted it and the catalogue was counted
  twice. Measured at NSIDE 32 for a 100 Jy Gaussian (FWHM 2.5 pixels) at
  RA 150 deg, Dec 20 deg on a 5 K Galactic map: 100.00 Jy remained, no pixel
  changed and the status was ``ABOVE_THRESHOLD``; now 0.27 Jy remains (0.24 Jy
  for the same sky in an ICRS map). Combining such a map (FWHM 1.5 pixels)
  with its catalogue through ``prepare_sky_model(representation="healpix_map")``
  put 200.00 Jy within 10 deg of the source; it now puts 100.02 Jy there. The
  transform is astropy's ICRS-to-Galactic rotation, the one point-to-HEALPix
  binning already uses; it agrees with that rotation written out as matrices
  (the ICRS-to-FK5 frame bias and the FK5 Galactic pole and node) to 1.7e-15 rad
  over four samples of 4000 random directions, and with the Hipparcos ICRS-to-Galactic matrix to 1.2e-7 rad (astropy
  defines Galactic from FK5 J2000, 23 mas from ICRS), far below the
  1.2e-4 rad pixel scale of NSIDE 8192, so the selected pixel is the one
  containing the true position. The ICRS and Galactic maps of one sky then agree to the
  Gaussian fit's accuracy on each pixel grid, not pixel for pixel, because the
  two grids sample the source differently. How closely depends on the
  positions: over five samples of 20 random positions (100 Jy source, FWHM 1.5
  pixels, NSIDE 32) the median difference in flux left was 0.004 to 0.008 Jy
  and the largest 0.01 to 0.99 Jy, the three largest for sources within 10 deg of
  a pole of one of the two grids. A map frame with no transform raises
  ``ValueError`` instead of proceeding. ICRS maps, and auto-detection
  (``catalog=None``) in any frame, give byte-identical results to before.
  Rerun catalogue-guided subtraction on Galactic maps (from
  ``pyradiosky_file``, ``skyh5_multifile`` or a user-built ``HealpixData``)
  and any combination built from it.

- The ``vlass`` loader no longer loads the second copy of a duplicated
  component, and by default loads the catalogue authors' main sample. Before,
  it requested only position, flux and shape columns from VizieR
  ``J/ApJS/255/30``, never saw ``DupFlag`` or ``QualFlag``, and loaded every
  row. Components in overlapping Quick Look images are listed twice, and the
  ``DupFlag = 2`` copy ("not the preferred version", Gordon et al. 2021,
  Sect. 2.2) was summed into the visibilities a second time. Measured on the
  CfA VizieR mirror on 2026-11-20 in a 1 deg cone at (RA, Dec) =
  (150, +2) deg with the default 2.5 mJy flux limit: 110 rows and 873.078 mJy
  were loaded; 7 rows (48.270 mJy, 5.53% of the loaded flux) were copies
  lying 0.015 to 0.436 arcsec from their preferred entries with flux ratios
  0.881 to 1.023. The copies' share is sample dependent: 2.38% to 31.57% of
  the loaded flux in five other cones at the same flux limit (2.38% in 2 deg
  at (150, +2) deg; 3.82%, 31.57%, 23.36% and 15.90% in 1 deg at (200, +30),
  (40, -20), (300, +60) and (10, +10) deg; remeasured on CfA on 2026-12-02),
  and 9.18% (17.622 of 191.864 mJy, 7 of 57 rows) in a 0.5 deg cone at the
  same centre with no flux cut (downloaded 2026-11-18). ``DupFlag = 2`` rows are now never loaded. The new
  ``row_selection`` option (Python keyword, or ``options.row_selection`` in a
  ``kind: vlass`` source) chooses the quality cut: ``main_sample`` (default,
  ``MainSample = 1``, "suitable for most users" in the VizieR notes),
  ``most_reliable`` (``QualFlag = 0``) or ``all`` (every component except the
  duplicates). In the 1 deg cone above, ``main_sample`` keeps 92 rows
  (722.352 mJy, 17.26% of the old loaded flux removed), ``most_reliable``
  90 rows (712.291 mJy, 18.42% removed) and ``all`` 103 rows (824.808 mJy).
  The rules are declared in the catalogue's registry entry and sent to
  VizieR with the flux cut, so ``max_rows`` counts selected rows; the loader
  re-checks the rows it receives, and the selection is recorded in
  ``provenance.notes``. No other catalogue's request or result changes.
  **Breaking:** the default VLASS sky now has fewer components. Reload VLASS
  skies and rerun their simulations; use ``row_selection: all`` to keep
  quality-flagged components, which include the lobes of some bright
  extended sources.

- Every VizieR point-catalogue loader now reads exactly one table, and returns
  an empty sky model, with its normal provenance and a warning naming the
  catalogue, region, flux limit and row selection, when VizieR selects no row
  of it. Each ``VizierCatalogEntry`` now names that table in the required
  ``vizier_table`` (e.g. ``J/ApJS/255/30/comp``, ``VIII/65/nvss``,
  ``VIII/1A/3cr``), which replaces the optional ``table`` substring; only that
  table is requested, and only a table of exactly that name is read. Before,
  whole catalogues were requested and the first table returned was read when
  the named one was absent, so an empty selection could read a sibling table
  and raise a raw ``KeyError``: ``3c`` (``'S178MHz'``, 1 deg cone, 1e4 Jy
  limit) and ``mals_dr2`` (``'FluxTot'``, a 10 arcsec cone on the pointing
  centre (169.8222, -5.4522) deg at a 1e4 Jy limit, where the answer holds a
  row of the pointing table, and the union of that cone with the one 1 deg
  east), both checked live. VizieR also returned rows
  of sibling tables (for example VLASS's ``subtile``) in the answer to an
  empty selection. An empty answer was also treated as a failed download
  and raised ``RuntimeError`` ("Failed to fetch ... the VizieR schema may have
  changed"): checked live on the CfA mirror on 2026-11-20 for ``nvss``,
  ``tgss``, ``sumss``, ``wenss`` and ``vlass`` with a flux limit above every
  source in a 1 deg cone, and, under the default VLASS selection, in any
  region whose components are all quality flagged (a 10 arcsec cone around a
  ``QualFlag = 1`` component now loads 0 rows; ``row_selection: all`` loads
  it). astroquery parses a failed answer (HTTP error, outage page, error
  VOTable) to the same empty list, so a query that comes back empty is
  repeated raw and the empty model rests on that one answer alone: it must be
  an HTTP 200 VOTable with no ``Error`` INFO or ``QUERY_STATUS="ERROR"``, no
  warning that a requested or constrained column is unknown in the loader's
  table (VizieR ignores an unknown constraint instead of failing), no row in
  that table and no row in any other. Any other repeat raises, with VizieR's
  message, the unknown column's name, or, if the repeat has rows the first
  answer lacked, a request to retry. Each sub-cone of a union is judged the
  same way, so a failed sub-cone now raises instead of leaving a partial sky.
  Compared live on the IDIA mirror with the previous commit for all 15
  catalogues in a 10 arcsec, 1 deg and 3 deg cone, a 2 x 2 deg box and a
  two-cone union, every load returns the same rows, positions and fluxes,
  except that ``mals_dr2`` no longer raises and ``wenss`` still fails on its
  masked integer column as before; only the requested identifier changed. Row
  order can differ between requests: one LoTSS DR1 load returned the same 16
  rows in another order, which changes the order the simulator sums them in. A
  ``max_rows`` request with no region returns as many rows as before, but
  which rows VizieR serves for it is not fixed by the query: of six identical
  requests for 5 rows of each table, no two returned the same rows for nine of
  the 15 catalogues on CfA (``vlass``, both LoTSS, all four GLEAM, both MALS)
  and ten on IDIA (those and ``nvss``; ``tgss`` gave two sets), and for
  LoTSS DR1 also in a 2 deg cone (2026-12-01). Which catalogues do so varies
  between runs, so these counts do not reproduce exactly. Why is not known.

- ``regrid_healpix_model`` now preserves physical Stokes-I intensity when
  changing the NSIDE of a ``planck``-labelled map. It regrids each channel in
  intensity space and converts back to the same brightness convention,
  accounting for the old and new pixel areas. Previously it averaged stored
  temperatures, which could silently reduce integrated intensity in
  nonuniform maps. Finite, strictly positive Planck temperatures are required.
  The Rayleigh-Jeans path, Q/U/V component-wise resampling, storage precision,
  frequency grid, coordinate frame and native-evidence protections are
  unchanged. Regenerate affected downsampled Planck maps and their simulations.

- Raw ICRS point-to-Galactic HEALPix conversion and unattached mixed-model
  combination now rotate each source's Q/U into the Galactic tangent basis
  before pixel accumulation. Previously only the positions changed frame.
  The rotation follows sampled-channel or spectral/Faraday evaluation and
  precedes brightness conversion and storage casts. I and V are unchanged;
  linear-polarization amplitude is preserved per source, while colliding
  contributions are summed in the target basis. Pixel-position quantization
  and native-evidence guards are unchanged. Regenerate affected Galactic maps
  and polarized simulations, and remove any external rotation compensation.

- Raw Galactic HEALPix-to-point conversion now rotates Q/U into the ICRS
  tangent basis of the returned RA/Dec. It previously transformed positions
  while copying the Galactic polarization components unchanged. The rotation
  uses local Galactic North's ICRS position angle in the IAU North-through-East
  convention, after native brightness-to-Jy conversion and before storage
  casts. Missing Q or U is treated as zero and may generate both output
  components. I, V, linear-polarization amplitude, pixel/channel selection and
  ICRS-input behavior are preserved. Attached-native-evidence protections are
  unchanged; regenerate affected point catalogs and polarized simulations.

- Point-to-HEALPix materialization and HEALPix-targeted combination now reject
  extended Gaussian components instead of silently binning their integrated
  flux into one pixel and discarding widths and position angles. Either axis
  being nonzero is enough to reject, including components smaller than a
  pixel; exactly zero-width components remain eligible for delta-source
  binning. The check runs before rasterization or scratch/output allocation,
  also covers Gaussian-bearing hybrid inputs requested as HEALPix, and cannot
  be bypassed by ``clear_other=False`` or the lossy-rasterization opt-in.
  Keep extended components in point-source or hybrid mode; those paths
  preserve their morphology.

- Point-to-HEALPix materialization now retains sampled polarization when the
  reference Q/U/V arrays are all zero. The allocation check includes an active
  sampled Q/U pair and independently optional sampled V, using the existing
  ``1e-20 Jy`` presence threshold. Previously the converter allocated only
  Stokes I and skipped the sampled polarization evaluator entirely. Reference
  fallbacks, nearest-channel selection and sampled values are unchanged.
  Regenerate affected materialized maps to recover the missing Q/U/V data.

- ``SkySolveRequest`` now copies its frequency axis and every point-source
  column into detached, bytes-backed read-only arrays and protects the column
  mapping against replacement or deletion. Mutating caller-owned inputs after
  request construction cannot change the request. ``Simulator.source_arrays``
  returns the same kind of detached inspection snapshot on each access.
  Public inspection can no longer change later visibility calculations or
  make executed frequencies disagree with the published result coordinates.
  Array shapes, dtypes, sampled spectra, boolean masks and absent optional
  columns are preserved; solver arithmetic and scientific fingerprints are
  unchanged.

- ``UnionRegion.area_sr()`` returns the exact solid angle of the union. It
  counted the HEALPix pixels whose centre lies in any member at
  ``nside=512``, an estimate whose error scales with the union's perimeter
  times the pixel size: 2.6% low for two disjoint 0.3 deg cones, 0.8-1.6%
  off for pairs of overlapping 0.5 deg cones, 0.1-0.2% at 1-2 deg. That area
  is the Poisson mean ``λ`` of region-limited ``poisson_confusion`` and isotropic
  ``extragalactic_point_sources`` draws, the acceptance fraction of their
  position sampler, the ``max_sources`` guard, and the ``λ`` in the log and
  provenance notes, so for unions of sub-degree members these disagreed by up
  to a few percent with the true area that the clustered and HEALPix draws
  (which follow the region geometry) realize. Members proven disjoint (two
  cones by their separation, two boxes by their RA/Dec intervals, a cone and
  a box by a conservative bounding-box test) now sum their closed forms
  exactly; disjoint pairs that test cannot prove go through the exact sweep
  below. Two overlapping cones subtract the closed-form
  spherical lens, and any other overlap (boxes, a cone and a box, three or
  more members) is integrated exactly in ``sin(dec)`` between the
  declinations where member boundaries meet. Overlapping members agree with
  independent 30-digit oracles to better than ``1e-12`` relative; a lone
  cone keeps the rounding of its own ``2 pi (1 - cos r)`` (``3e-10`` at
  0.05 deg). The sweep's cost grows roughly as the cube of the number of
  overlapping members: about 5 ms for ten sub-degree members. The
  ``nside`` keyword is removed, so the signature matches
  ``SkyRegion.area_sr()``, and a union with a member that is not a cone, box
  or union raises ``TypeError``. ``ConeRegion.area_sr()`` returns ``4 pi`` for
  a radius above 180 deg (it returned ``2 pi (1 - cos r)``, e.g. ``2 pi`` at
  270 deg, although the cone contains every direction). Cone, box and
  region-free draws are bit-identical (pinned in
  ``tests/characterization/test_region_draw_pins.py``, measured before and
  after the fix on osx-arm64 for py311 and py312; the other platform cells
  fail closed). Seeded union draws change; see the migration guide.
- Region-limited ``extragalactic_point_sources`` draws keep their expected
  source count. The clustered point form (the default) and the streamed
  ``healpix_map`` form kept the Poisson rate only on pixels whose *centre*
  lies inside the region (``SkyRegion.healpix_mask``), and the point form
  then dropped dithered positions outside it, so the drawn count was
  ``density x (in-region area of centre-inside pixels)`` instead of the logged
  ``λ = density x region area``. At the default ``nside=64`` a 0.3 deg cone
  drew nothing, a 0.6 deg cone 43%, 1-2 deg cones 84-88%, a 5 deg cone 96%
  and a 2x2 deg box 78% of ``λ``; total flux and confusion noise were low by
  the same factor, and a HEALPix map counted each boundary pixel fully or not
  at all. Both forms now draw on every pixel that intersects the region,
  dither each source uniformly inside its pixel (1/256 child granularity),
  reject positions outside the region, and (for ``healpix_map``) bin the
  survivors back into their pixels, so ``E[N] = λ`` for cones, boxes and
  unions of any size, measured within Poisson error at ``nside`` 32, 64
  and 128. A region-limited ``healpix_map`` is now a sparse map on those
  intersecting pixels rather than the centre-inside ones. The new
  ``SkyRegion.healpix_cover(nside, coordinate_frame, nest=...)`` returns that
  conservative cover (every pixel whose centre lies within
  ``healpy.max_pixrad`` of the region; exact for cones, a bounding-box superset
  for boxes); ``healpix_mask`` keeps its centre-inside meaning. The isotropic
  point form was already correct and is unchanged; draws without a region are
  bit-identical (pinned in
  ``tests/characterization/test_extragalactic_full_sky_pins.py``, measured on
  osx-arm64 for py311 and py312; the other platform cells fail closed).
  Seeded region-limited clustered and HEALPix realizations change; see the
  migration guide.
- A HEALPix run uses its maps' own NSIDE when no ``nside`` is requested.
  The Simulator handed sky preparation a hard-coded ``nside=64`` whenever no
  source wrote one, so in ``healpix_map`` mode every ``pyradiosky_file`` or
  ``skyh5_multifile`` map at any other NSIDE -- loaders with no ``nside``
  option, so the user could not fix it -- failed after loading with
  "requested nside=64", a value the user never wrote, and ``kind: gsm2008``
  (and ``gsm``, ``gsm2016``, ``lfsm``, ``haslam``), which load at 32 when
  ``options.nside`` is omitted, failed the same way. One rule,
  ``radiosim.core.healpix_nside.decide_healpix_nside``, now chooses the NSIDE:
  an ``nside`` the document writes is honoured exactly as before; otherwise
  the HEALPix inputs' own NSIDE is used with no regrid; inputs at different
  NSIDEs are never reconciled by picking one -- the run raises
  ``HealpixNsideConflictError`` (a ``ValueError``) naming each input's NSIDE
  and the ``sky_model.sources[i].nside`` / ``...options.nside`` key that
  changes it; and a sky with no HEALPix input is still materialized at the
  documented default 64. An option default (``diffuse_sky`` and ``pysm3`` at
  64, ``fits_image`` and ``realistic_foreground`` at 128) is no longer treated
  as a run-wide request. ``radiosim validate`` reports every conflict the
  document alone determines (two different requests, or option defaults that
  disagree) before any loader runs, as ``healpix_nside_conflict``. Results of
  every configuration that already ran are bit-identical (checked for explicit
  requests, the hybrid fixture and the point-materialization default); no
  characterization pin changed. The coarse-sampling advisory now ends "the
  run's NSIDE is unchanged" and runs before loading only when the document
  fixes the NSIDE.
- An unquoted sexagesimal YAML value no longer moves the site. PyYAML's YAML
  1.1 rules read ``longitude_deg: 21:25`` as the base-60 integer ``1285``;
  nothing range-checked it and the resolved location wrapped it to ``-155``
  degrees, so ``radiosim validate`` passed and the simulation ran on the other
  side of the Earth (the same input for latitude passed validation and failed
  at setup). Every RadioSim YAML read (``load_config``, ``Simulator.from_yaml``,
  the CLI, and the resolved-configuration read-back) now uses
  ``radiosim.io.yaml_loader.RadioSimYamlLoader``: ``SafeLoader`` without the
  YAML 1.1 sexagesimal integer/float forms and without leading-zero octal
  integers (``010`` was ``8``). Such a scalar stays text, so a numeric field
  rejects it with a schema error naming the field and telling the user to
  write decimal degrees; RadioSim does not parse sexagesimal angles. Every
  other scalar (decimal, signed, ``1_000``, hex, binary, ``1.0e+8``,
  ``.inf``/``.nan``, the YAML 1.1 booleans, ``null``, timestamps) resolves
  exactly as before. Site coordinates are now range-checked by one rule in
  ``radiosim.utils.geodesy`` (``validate_site_latitude_deg`` /
  ``validate_site_longitude_deg``, raising ``SiteCoordinateError``) wherever a
  site enters -- ``instrument.location``, the CLI's ``--latitude`` /
  ``--longitude``, locations embedded in dataset and known-telescope sources,
  the observability plan, ``get_location_and_time`` and the resolved
  location: latitude finite in ``[-90, 90]``, east longitude finite in
  ``[-180, 360)``. A value outside is rejected, never wrapped.

  **Breaking:** a longitude outside ``[-180, 360)`` (previously wrapped), an
  unquoted sexagesimal value, and a leading-zero integer that relied on octal
  are rejected or read differently. See :doc:`migration_guide`.
- A saved HDF5 result stays readable after the installed RadioSim version
  changes. ``provenance_sha256`` binds the producer version, and
  ``load_result_hdf5`` recomputed it from the version installed at read time,
  so a file written by ``0.4.0`` and read under any other release failed with
  ``UnsafeResultInputError``. The reader now verifies the digest against the
  ``radiosim_version`` the file records, so tampering with that attribute (or
  any other recorded field) is still detected while a release change is not.
  The file's ``schema_version`` remains the only compatibility key; a newer
  format is still refused with ``UnsupportedSchemaVersionError``, whose message
  now names the upgrade remedy instead of the re-run guidance meant for older
  formats. Results gain ``radiosim_version`` (the producer: the installed
  version at build time for a live result, the recorded one for a loaded
  result), the writer stores that value rather than the version installed at
  save time, a ``ResultProducerVersionWarning`` reports a cross-release read
  without failing it, the UVFITS / Measurement Set ``radiosim_version=``
  HISTORY line reports the producer, and the summary JSON (``1.3.0``) records
  ``result.radiosim_version`` so its ``provenance_sha256`` is checkable from
  the document. **Breaking:** ``build_loaded_simulation_result`` requires
  ``radiosim_version=``. No digest changes. See the migration guide.
- The ``rime`` solver now runs under one pinned, offline, recorded IERS
  Earth-orientation table instead of whatever astropy found or downloaded.
  ``execution.offline`` never reached astropy: with astropy's default
  ``auto_download`` the point, HEALPix and hybrid solves downloaded a new
  ``finals2000A.all`` (even under ``offline: true``), and on an offline machine
  with the locked ``astropy-iers-data`` every date more than 30 days past its
  last measurement crashed inside the solve with astropy's ``IERS_Auto``
  staleness error. The table actually used was not recorded, and a different
  ambient table moves the fringe phase (0.05-0.41 degrees on a 300 m baseline
  at 200 MHz between real tables), so identical inputs gave different
  ``scientific_sha256`` on different machines. Both direct-sum solvers, their
  hybrid sum, the observability planner, the UVFITS / Measurement Set
  projection, writers (including their read-back verification) and readers,
  and the metadata read of a dataset-backed instrument (``layout_file`` with
  ``format: uvfits`` / ``measurement_set``) now evaluate UT1-UTC and polar
  motion from the packaged
  ``astropy_iers_data/data/finals2000A.all`` -- the table m-mode already used --
  with ``auto_download`` off and ``iers_degraded_accuracy="error"``, restoring
  the caller's astropy IERS state afterwards (also on error), and never
  download. The new module ``radiosim.core.iers`` owns this policy and imports
  the m-mode helpers rather than copying them. A ``rime`` observation with any
  sample centre outside the table (including its predicted span) is rejected
  during resolution with issue code ``iers_range`` on ``obs_time.start_time``,
  naming the table's last covered date, the installed ``astropy-iers-data``
  version and the remedy (``pixi update astropy-iers-data``); a hand-built
  request or a direct ``calculate_visibility`` / ``calculate_visibility_healpix``
  call raises ``IersCoverageError`` with the same message before computing.

  **Breaking:** the ``rime`` arm of the solver record gains the required fields
  ``iers_table_sha256`` (hashed into ``scientific_sha256``, as m-mode's is) and
  ``iers_package_version`` (projected out of ``scientific_sha256`` and bound by
  ``provenance_sha256``); they are written to HDF5, the summary JSON and the
  standard-format projection record, and a stored ``rime`` record without them
  is rejected. Every ``rime`` ``scientific_sha256`` changes. Visibilities
  change wherever the ambient table differed from the packaged one: on astropy
  8.0.1 (the ``py312`` environment) ``IERS_Auto`` substitutes IERS-B polar
  motion, so every ``py312`` cube changes slightly; under astropy 7.1.0 the
  workload dates were unchanged. A ``rime`` date outside the installed table,
  which previously downloaded or crashed, is now a configuration error. See
  :doc:`user_guide/earth_orientation` and :doc:`migration_guide`.

  Characterization: every tier-6 shipped-configuration ``scientific_sha256``
  pin and every ``osx-arm64-py312`` cube pin is re-measured on
  ``osx-arm64-py311`` and ``osx-arm64-py312`` (two fresh processes each). The
  previous ``osx-arm64-py312`` cube pins are reproduced bit for bit only by
  disabling the fix and letting astropy 8.0.1's ambient ``IERS_Auto`` (which
  substitutes IERS-B polar motion: ``x_p`` 0.144115" against the packaged
  0.144124" at 2025-01-01) supply Earth orientation, so they pinned the
  defect, not a retained code path, and are replaced rather than kept as an
  ablation. The ``linux-64-py312`` and ``osx-64-py312`` cube cells, measured
  under that same ambient table, and the non-arm ``scientific_sha256`` cells
  cannot be re-measured here and are dropped; they fail closed until
  measured. The py311 cube cells are kept: astropy 7.1.0's ambient table holds
  the packaged values, and the osx-arm64-py311 cubes are bit-identical before
  and after. Under the pinned table the point-source workloads give
  bit-identical cubes in both Python environments on osx-arm64, which shows
  the py311/py312 difference formerly attributed to astropy's ``AltAz``
  transform was the ambient IERS table. Tier-4, tier-5, tier-7 and the m-mode
  pins are unchanged (the m-mode solver record gains no field).
- Valid site heights no longer crash ``Simulator.setup()``. Setup rejected
  every negative height and, because astropy's geodetic -> geocentric ->
  geodetic round trip turns ``0.0`` into about ``-3e-10 m``, also rejected
  ``height_m: 0.0`` at about half of all sites. Heights are WGS84 ellipsoidal
  heights, for which zero and negative values are ordinary (coastal geoid
  lows, the Dead Sea shore near -410 m). One rule,
  ``radiosim.utils.geodesy.validate_site_height_m``, now applies everywhere a
  site height enters -- ``instrument.location``, the CLI's ``--height``,
  heights embedded in dataset and known-telescope sources, the observability
  plan, and ``get_location_and_time``: a finite height in
  ``[-12000, 100000]`` m (below the deepest point of the solid Earth's
  surface up to the Karman line). The configured value is checked exactly;
  round-tripped heights are checked with a 1 micrometre allowance. NaN,
  infinities and heights outside the range are rejected with a typed error
  naming the range.

  **Breaking:** a height above 100 km, which used to set up, is rejected. See
  :doc:`migration_guide`.
- Every ``measurement_set`` instrument source failed: the metadata-only reader
  passed a ``pathlib.Path`` to pyuvdata 3.2.1, whose Measurement Set reader
  calls ``filename.rstrip``. Instrument datasets now reach pyuvdata as a
  ``str``. A Measurement Set whose spectral windows each hold one channel also
  failed, because pyuvdata skips single-channel windows by default and then
  finds "no valid data"; the instrument read now includes them. Tests write a
  real Measurement Set with pyuvdata and set it up through ``from_yaml`` and
  ``from_parameters``.
- A baseline whose direction lies within about ``1.4e-14`` degrees west of
  north folded to exactly ``180.0`` (``degrees(atan2(E, N)) % 180`` rounds to
  the period), which failed the ``[0, 180)`` check and so failed setup on valid
  layouts -- 198 of the 54 615 baselines of a full-precision HERA-331-style
  hexagon. Both the resolver and the ``ResolvedBaseline`` validator now use one
  shared fold that canonicalises the direction by an exact negation (so a
  baseline and its reverse fold to identical bits) and maps a result of
  exactly 180 to 0, the same axis. A wrapped ``azimuth_ranges_deg`` window
  that contains 0 selects those baselines; one that excludes 0 does not. No
  baseline vector, sign, conjugation or ``uvw`` changes. A baseline with a
  non-negative North component keeps its exact azimuth bits; one pointing
  south of east-west is now folded from its reverse and may differ from the old
  value in the last bits (at most about ``4e-14`` degrees), far inside the
  ``1e-12`` degree window-edge allowance and recorded in no digest.
- Tapered circular-aperture beams were not the far fields of the illumination
  they documented, including the default beam of every example configuration
  (``circular_aperture`` with a 10 dB ``gaussian`` taper). The Gaussian taper
  evaluated ``p Airy(u) + (1 - p) exp(-alpha u^2)``, reusing the
  *aperture-plane* exponent ``alpha = T ln10 / 20`` as the far-field one (an
  untruncated aperture Gaussian radiates ``exp(-pi^2 u^2 / (4 alpha))``, so the
  far-field exponent scales as ``1/alpha``): its half-power width was ``1.074`` instead
  of ``1.149 lambda/D`` at 10 dB, and at 20 and 30 dB it was *narrower* than
  the uniform Airy beam (``0.795`` and ``0.641`` instead of ``1.297`` and
  ``1.464``). The ``parabolic`` and ``parabolic_squared`` tapers used
  ``p = 10^(-T/20)`` as a far-field mixture weight, so a 10 dB request
  realized a 14.5 dB (17.5 dB) edge; the illumination-derived taper of
  ``analytical_illumination`` fed its derived edge into the same formulas. The
  ``cosine`` taper was the one-dimensional line-source pattern
  ``cos(pi u / 2) / (1 - u^2)``, with a ``2.38 lambda/D`` half-power width
  instead of the circular aperture's ``1.297``. Every taper is now the exact
  Hankel transform of its illumination ``f(rho)``, with
  ``edge_taper_db`` the *realized* edge ``f(1)/f(0) = 10^(-T/20)``: the
  ``gaussian`` taper is the truncated Gaussian ``exp(-alpha rho^2)``, the
  pedestal tapers are ``C + (1 - C)(1 - rho^2)^n``, and ``cosine`` is
  ``cos(pi rho / 2)`` on the disk (a fixed profile with a zero edge, which
  takes no ``edge_taper_db``). They are evaluated through Sonine's integral in
  lambda functions and agree with an independent quadrature to about
  ``1e-15``. The ``aperture_physics`` pupil uses the same realized-edge
  pedestal (convention ``radiosim.circular_stage1_pupil_profiles.v2``), and
  ``radiosim.core.jones.beam.analytic``'s taper functions now delegate to the
  runtime evaluator.

  **Breaking:** every run whose beam is a tapered circular aperture or an
  ``analytical_illumination`` model changes, the default beam among them; the
  handler scientific fingerprint of those beams gains the
  ``radiosim.circular_taper_exact_hankel.v1`` convention (uniform,
  rectangular, elliptical, numerical and BeamFITS handlers are unchanged); a
  Gaussian edge taper above about 600 dB is rejected with
  ``BeamSamplingDerivationError`` when the beam loads. The tier-6/7
  characterization digests of the tapered workloads and shipped
  configurations are re-pinned (osx-arm64 cells; the earlier six-cell pins
  remain as an explicit pre-exact-taper ablation), and so are the m-mode
  family observation sets. See :doc:`migration_guide`.

- ``jones.D`` with ``kind: ixr`` produced no leakage. Both feeds received the
  same ``d = |d| e^{i phi}`` in ``[[1, d0], [-d1^*, 1]]``, which is
  ``sqrt(1 + |d|^2)`` times an SU(2) rotation: its Carozzi & Woan intrinsic
  cross-polarization ratio was infinite for every ``ixr_db``, an unpolarized
  sky acquired exactly zero cross-hand power (about ``0.10`` of Stokes I per
  cross hand is expected at 20 dB), and the user got an array-wide ``Q``/``U``
  rotation instead. ``kind: ixr`` now realizes the Hermitian
  ``D = [[1, d], [d^*, 1]]``, whose singular-value IXR equals ``ixr_db``
  exactly for every phase. ``D`` itself now uses the Conway & Kronberg / CASA
  ``D``-table form ``[[1, d0], [d1, 1]]`` (Thompson, Moran & Swenson 2017,
  Chapter 4), so a CASA ``d_X``/``d_Y`` (or ``d_R``/``d_L``) pair is written
  as ``d0``/``d1`` unchanged; before, an imported CASA leakage produced the
  cross hand ``c (d_X - d_Y)`` instead of ``c (d_Xp + d_Yq^*)``.

  **Breaking:** every run with ``jones.D`` changes (``explicit`` and
  ``frequency_polynomial`` values whose ``d1`` was written for the old
  ``-d1^*`` lower-left entry must be rewritten as ``-conj(d1)``); an antenna
  whose two feeds do not both come from the same ``ixr`` specification --
  for example a single-feed ``ixr`` override, or an ``ixr`` array with one
  feed overridden explicitly -- is rejected during setup, because it
  could not realize the configured IXR; and ``leakage_pair_from_ixr_db`` is
  the new two-feed conversion. See :doc:`migration_guide`.

- The ionospheric ``Z`` dispersive phase had the sign of a delay,
  ``exp(-2 pi i k_TEC sTEC / nu)``. A plasma's refractive index is below one,
  so it *advances* the phase and delays only the group; under RadioSim's own
  delay convention (``Kd = exp(-2 pi i nu tau)``, ``K = exp(-2 pi i b.s)``)
  the factor is ``exp(+2 pi i k_TEC sTEC / nu)``. The old sign gave a negative
  group delay and refracted sources toward *lower* TEC -- 37 arcsec per
  0.01 TECU/km at 150 MHz in the wrong direction, a 74 arcsec error; they now
  move toward higher TEC. The Faraday-rotation half of ``Z`` is unchanged.

  **Breaking:** every run with a ``jones.Z`` electron column changes: the
  per-antenna dispersive phase is conjugated, so the visibility of a
  ``gradient`` screen and every other non-common phase changes sign; a
  ``constant`` screen still cancels on every baseline. See
  :doc:`migration_guide`.

- Full-efield BeamFITS beams (``normalization: uvbeam_peak_common_v1``) applied
  the file's beam-frame matrix ``J_native`` directly to the celestial
  ``(North, East)`` coherency: ``E = C^dagger J_native`` relied on ``P`` for
  the per-direction rotation between the two bases, but ``P`` is the identity
  on the ``fixed`` and unspecified mounts every layout-file and known-telescope
  instrument resolves to. Off the meridian linear polarization went to the
  wrong feeds (a ``Q = 1`` source ten degrees East of the zenith gave
  ``XX = 0.97, YY = 0.00`` against a true ``0.01, 0.99``), and with
  ``beams.pointing`` the beam's
  polarization basis did not rotate with its pattern. ``E`` is now
  ``C^dagger J_native R(psi(s))``, with ``psi`` the position angle of the beam
  frame's own zenith (the parallactic angle without a pointing offset), which
  is single valued through the zenith and matches the first-principles dipole
  projection ``v_f = d_f . E`` to ``1e-9`` through the public path. The
  response to an unpolarized or purely circular (``Q = U = 0``) source is
  unchanged; any source with linear polarization changes in every
  correlation, ``XX + YY`` included, because a non-unitary efield Jones leaks
  ``Q``/``U`` into the parallel hands. Scalar, analytic and squint beams are
  untouched.

  **Breaking:** polarized full-efield visibilities and fingerprints change; a
  full-efield beam on an antenna whose resolved mount is ``alt-az``, Nasmyth or
  ``equatorial`` is rejected during setup with the new
  ``FullEfieldMountError`` (``P`` would rotate a second time, or the mount
  contradicts the file's fixed one); ``load_beam_system`` gains the
  keyword ``site_latitude_rad``, required for full-efield assignments; and the
  recorded ``factorization_convention`` is now
  ``receptor_conjugated_celestial_native_efield_v2``. See
  :doc:`migration_guide`.

- ``subtract_bright_sources`` clipped every non-positive pixel of the
  subtracted cube to ``float64`` tiny, even under Rayleigh-Jeans, where a
  negative ``T_RJ`` (a mean-subtracted or interferometric map) is a valid
  value, and under Planck it silently switched any channel holding a
  non-positive pixel to Rayleigh-Jeans. It now subtracts in intensity with the
  model's own convention and clips nothing: under Rayleigh-Jeans negative
  pixels are kept and pixels no fit touched keep their input values exactly;
  under Planck a non-positive input map, a subtracted pixel outside the
  inpaint mask without a positive intensity, or a non-positive finished
  (inpainted) map raises ``ValueError``.
- ``fits_image`` zeroed negative Stokes-I pixels of a ``Jy/sr``, ``Jy/beam``
  or ``Jy/pixel`` image even under Rayleigh-Jeans. The Rayleigh-Jeans
  conversion is now linear for every pixel; under Planck a negative pixel
  raises.
- The HEALPix solver docstring claimed the Rayleigh-Jeans conversion was
  applied while the default was Planck; it now documents the convention that
  is actually applied.
- ``sky_model.sources[].tangent_polarization_frame`` was validated, copied
  into the resolved configuration and recorded in provenance, but never
  applied: a ``position_angle: north_through_west`` or
  ``coordinate_frame: galactic`` declaration gave visibilities and a
  ``scientific_sha256`` bit-identical to declaring nothing, under both
  ``rime`` and ``mmode``. ``Simulator`` setup now applies each source's
  declaration to that source's loader output before combination and before
  either solver: ``north_through_west`` negates ``U`` (point ``stokes_u``, the
  per-channel ``spectrum.stokes_u`` and HEALPix ``u_maps``) through
  ``TangentPolarizationFrame.to_canonical``, and a linearly polarized HEALPix
  payload then carries the canonical frame through the stored-native identity.

  **Breaking:** a declared ``coordinate_frame`` that is not the payload's own
  frame -- any non-``icrs`` value on a point source, or a HEALPix map declared
  in the other frame -- now raises ``ValueError`` instead of being ignored.
  A declared polarized HEALPix source combines with other sources as long as
  every polarized contribution is canonical in one coordinate frame (see the
  HEALPix-combination entry below). See :doc:`migration_guide`.

- ``load_pysm3`` (``kind: pysm3``) with ``include_polarization=True`` returned
  PySM3's HEALPix/COSMO ``Q``/``U`` -- position angle North through *West*,
  ``U_COSMO = -U_IAU`` -- under RadioSim's IAU North-through-East reading, so
  every PySM3 polarization angle was mirrored. The loader now negates ``U``
  after the Galactic-to-ICRS spin-2 ``rotate_map_alms`` rotation (the order
  matters: the rotation is defined for the COSMO field, and rotating an
  already-flipped field turns every angle by the transport angle in the wrong
  sense), and the payload carries the canonical ICRS tangent frame. Against an
  astropy parallel-transport oracle the loaded angle now agrees to 0.3 deg;
  the old output was off by up to 90 deg.

  **Breaking:** the sign of PySM3 Stokes ``U`` changes, and with it every
  polarized PySM3 visibility. A ``tangent_polarization_frame`` on a
  ``pysm3`` source describes the loader's (IAU) output, so only the canonical
  ICRS declaration is accepted; ``north_through_west`` would flip ``U`` twice
  and is rejected. A polarized PySM3 payload combines with other sources,
  including inside ``realistic_foreground`` and with a point catalogue in a
  hybrid run, and the combined payload carries the canonical ICRS frame.

- HEALPix combination (``prepare_sky_model``, ``combine_healpix``, and the
  HEALPix pile of a hybrid run) read every input map through the *target*
  ``brightness_conversion``, so a map labelled ``rayleigh-jeans`` combined
  into a ``planck`` target was read as Planck kelvins, and the reverse. Adding
  any second source triggered it: under ``sky_model.brightness_conversion:
  planck`` an RJ skyh5 / ``pyradiosky_file`` map (always RJ when polarized)
  next to a point catalogue in a hybrid run lost ``x / (e^x - 1)`` of its
  intensity -- 17% for a 20 mK map at 150 MHz -- so
  ``V_hybrid != V_point + V_healpix``; mixed 20 mK maps were off by about 9%.
  Each HEALPix input is now converted to intensity from **its own** label
  (Rayleigh-Jeans linearly, Planck with the exact law), intensities are
  summed with the binned point sources, and the sum is converted once into the
  target label, which the output model carries. Inputs and target all
  ``rayleigh-jeans`` keep the exact kelvin sum, bit for bit, and a single
  input is returned unchanged. Q/U/V maps remain K_RJ under either label.
  ``planck`` inputs with ``T <= 0`` or non-finite pixels now raise under a
  ``rayleigh-jeans`` target too (they were passed through), a negative summed
  intensity under a ``planck`` target raises, an unknown target name raises
  instead of selecting Planck, and a declared ``monopole_k`` is dropped
  (the measured full-sky monopole stands in) when labels differ, because a sum
  of kelvins in different labels is not a temperature in either (in the
  HEALPix-only result and in the hybrid result alike). The Planck read-back
  error names the combining step, and an input whose polarized maps carry
  ``polarization_brightness_conversion='planck'`` is refused, because
  combination sums Q/U/V as K_RJ.

- ``prepare_sky_model`` refused every combination that included a
  canonically framed polarized HEALPix map (``pysm3`` with
  ``include_polarization``, or a source with a declared
  ``tangent_polarization_frame``), which turned a polarized PySM3 map plus a
  point catalogue in a hybrid run into a hard failure. It now combines them
  whenever every polarized contribution is canonical IAU north-through-east
  in one coordinate frame: each attached input is validated against its
  stored values, Q/U are added as stored (never flipped again), and the
  combined HEALPix payload carries a fresh canonical stored-native identity
  in its own frame. HEALPix inputs in different coordinate frames, linearly
  polarized point sources binned into a Galactic framed map, and a
  ``point_sources`` result that would convert the framed map are still refused
  with a ``ValueError`` naming the reason.

- The BBS / makesourcedb / WSClean reader (``load_bbs``, ``kind: bbs``)
  ignored ``LogarithmicSI`` and evaluated every ``SpectralIndex`` list as a
  log10 polynomial, ``log10 S = log10 I + sum_k c_k (log10(nu/nu0))**(k+1)``.
  WSClean writes component lists with ``LogarithmicSI=false`` by default,
  which is an ordinary polynomial in Jy, ``S = I + sum_k c_k (nu/nu0 - 1)**(k+1)``
  (WSClean ``component_list.rst``; DP3 ``base/PointSource.cc``). On the WSClean
  documentation example, component ``s1c0`` at ``nu/nu0 = 1.3`` is
  -8.68 mJy; RadioSim gave +0.72 mJy. ``LogarithmicSI`` is now read per row,
  then from the format-line default, then as ``true`` (the DP3
  ``SkymodelToSourceDB`` default); values are case-insensitive ``true`` /
  ``false`` and anything else raises ``ValueError``. Ordinary-polynomial rows
  are a first-class spectral form: ``PointSourceData.ordinary_polynomial_mask``
  marks them, ``SpectralType.ORDINARY_POLYNOMIAL`` names them, the ``rime``
  solver evaluates them exactly at every channel (no clipping: the flux may be
  zero or negative), and Q/U/V follow the same fractional shape ``S(nu)/I``
  as every other RadioSim spectral form. DP3 itself scales only Stokes I by
  either spectral form (Q/U follow I only through a rotation-measure
  polarized fraction, and V never does); RadioSim's uniform scaling is
  unchanged for log10 spectra and now also applies to ordinary ones.
  ``write_bbs`` writes ``LogarithmicSI=false`` on those rows, and a row's own
  ``ReferenceFrequency`` whenever it differs from the header, so
  ``write_bbs`` / ``load_bbs`` round trips preserve both spectral forms
  exactly. Files without ``LogarithmicSI``, or with ``true``, load exactly as
  before.

  **Breaking:** a ``LogarithmicSI=false`` component with negative or zero
  Stokes I (a CLEAN component) is now kept instead of dropped; only a
  non-finite Stokes I is dropped on those rows (a logarithmic row with
  non-positive I is still dropped, because ``log10 S`` is undefined there).
  An ordinary-polynomial row with an empty ``SpectralIndex`` is flat, not the
  ``-0.7`` default of a logarithmic row. ``spectral_index`` on an
  ordinary-polynomial row is only the local slope ``c_0 / I`` at ``nu0``, kept
  for display. Paths that cannot evaluate an ordinary polynomial refuse it
  with ``ValueError`` instead of reading it as a power law:
  ``materialize_healpix_model``, HEALPix combination (``prepare_sky_model``
  to ``healpix_map``), catalog-guided ``subtract_bright_sources`` and
  ``to_pyradiosky`` / ``save_skyh5``. ``execution.simulator: mmode`` rejects
  such a sky with ``mmode_public_spectrum`` (an ordinary-polynomial payload
  always carries at least two ``spectral_coeffs`` columns, so even a one-term
  line reaches that gate). An ordinary-polynomial source with zero reference
  Stokes I cannot carry Q/U/V. See :doc:`migration_guide`.

- Brightness units in the HEALPix file loaders lost their SI prefixes and
  silently defaulted to kelvin. ``fits_image`` classified ``BUNIT`` by
  upper-cased substring (``"JY/BEAM" in bunit``), so ``mJy/beam`` was read as
  Jy/beam (1000x too bright), ``uJy/beam`` 1e6x too bright, ``MJy/sr`` 1e6x
  too faint, ``mJy/pixel`` 1000x too bright, and ``mK`` / ``uK`` fell through
  to K (1000x / 1e6x too bright). ``pyradiosky_file`` took
  ``stokes.value`` as kelvin after an optional ``jansky_to_kelvin``, so
  ``mK`` / ``uK`` HEALPix maps were 1000x / 1e6x too bright and ``mJy/sr``
  maps 1000x too bright; ``skyh5_multifile`` converted only the exact string
  ``"Jy / sr"`` and passed every other unit (``mK``, ``uK``, ``mJy / sr``,
  ``MJy / sr``) through as kelvin. All three now parse the unit through one
  shared helper, ``radiosim.core.sky.support.brightness.parse_brightness_unit``,
  which delegates to ``astropy.units`` and reduces the unit to a canonical
  kind (``K``, ``Jy/sr``, ``Jy/beam``, ``Jy/pixel``) plus its exact scale.
  Temperature units scale exactly onto K; prefixed ``Jy/sr`` scales onto
  Jy/sr before the existing Rayleigh-Jeans conversion; the FITS beam- and
  pixel-area handling and the ``brightness_conversion`` label are unchanged.
  Unprefixed upper-case FITS spellings (``JY/BEAM``, ``JY/SR``, ``JY/PIXEL``,
  ``K``) and ``K_RJ`` / ``K (RJ)`` are still accepted; an upper-case
  *prefixed* spelling (``MJY/SR``, ``MK``) is rejected because it cannot
  distinguish milli from mega. Unprefixed K, Jy/sr, Jy/beam and Jy/pixel
  inputs produce the same numbers as before. New gating tests compare every
  loader against first-principles Rayleigh-Jeans temperatures computed with
  ``astropy.constants``; see :doc:`migration_guide`.

  **Breaking:** a FITS image with a missing, empty or unrecognised ``BUNIT``
  (including ``K_CMB`` and a bare ``Jy``) now raises ``ValueError`` naming the
  value and the accepted units instead of being read as kelvin, and a
  ``skyh5_multifile`` HEALPix file whose ``Data/stokes`` ``unit`` attribute is
  missing, empty or not a temperature / ``Jy/sr`` unit is rejected the same
  way.

- ``fits_image`` read a frequency-axis ``CUNITn`` outside ``Hz``/``kHz``/
  ``MHz``/``GHz`` (for example ``THz``) as hertz. Any frequency unit is now
  scaled through ``astropy.units``, a missing ``CUNITn`` is still hertz (the
  FITS WCS default), and a non-frequency unit raises ``ValueError``.

- The ``franzen2019_gleam_154mhz`` source-count preset (Franzen et al. 2019,
  PASA 36, e004), the default ``dn_ds`` of ``poisson_confusion`` and of the
  ``realistic_foreground`` confusion layer, carried the quadratic coefficient
  of its ``log10(S^2.5 dN/dS)`` polynomial as ``+0.388`` instead of the
  published ``-0.388``. The Euclidean-normalized counts were U-shaped, with a
  minimum near 0.43 Jy instead of a maximum near 2.4 Jy, so the faint and
  bright ends were grossly inflated: 2.8x too many sources for 0.1-1 Jy, 250x
  for 10 mJy-1 Jy, about 1.8e6x for 1 mJy-3.3 Jy, and about 7200 sources
  between 30 Jy and the fit's 75 Jy limit over the full sky instead of about
  52. Only ``S = 1 Jy`` was
  unaffected, which is the one flux the existing tests checked. Every
  confusion realization drawn from this preset changes, in source count and
  in flux distribution, for the same seed; integrated counts now agree with
  the Intema 2017 and Gervasi 2008 presets to within 10 per cent over
  0.05-10 Jy. New gating tests check the preset away from 1 Jy against an
  independent transcription of the published fit, the shape of the counts,
  the other presets, and a seeded Poisson realization; see
  :doc:`migration_guide`.

- UVFITS and Measurement Set exports (both ``rime`` and ``mmode``) were
  phase-conjugated relative to the convention their metadata declares: the
  writer handed RadioSim's internal zenith-referenced
  ``exp(-2*pi*i*(u*l + v*m + w*(n-1)))`` cube to pyuvdata as *unprojected*
  data, which pyuvdata defines as ``exp(+2*pi*i*(u*l + v*m + w*n))``. A source
  at the declared phase centre carried twice its in-memory fringe phase,
  images peaked at ``(-l, -m)``, and non-coplanar baselines kept a spurious
  ``exp(-2*pi*i*w)``. The writer now stores
  ``conj(V) * exp(+2*pi*i*b_up*nu/c)`` per baseline and channel, for all four
  correlations, before pyuvdata phases to the first-time zenith. Every exported
  visibility value changes; the ``PROJECTION_TRANSFORMATION`` identity moves to
  ``radiosim-conj-times-exp-plus-2pi-i-w-to-pyuvdata-unprojected+astropy-zenith-icrs+pyuvdata-phase_to_time.v2``,
  ``HISTORY`` gains a ``visibility_convention=`` line, and files written with
  the ``.v1`` identity are rejected on read. HDF5 and summary JSON keep the
  internal convention. Gating tests now check exported files against Astropy
  geometry and Stokes expectations instead of against the writer's own
  projection; see :doc:`migration_guide`.

- Direct RIME Gaussian morphology now projects full ENU baselines onto each
  source's apparent tangent plane and transports the catalogue position angle
  and local angular scale. Off-axis and non-coplanar Gaussian amplitudes change.
  Corrected production fingerprints are separate from historical horizontal-UV
  ablations; zero-size sources and zero-baseline integrated flux are unchanged.

- Native Linux x86-64 polarized production fingerprints were measured on a
  physical AMD Ryzen 9 5900X in both locked Python environments. Six additional
  digests accompany the existing observations; all previous production and
  legacy pins are retained, and the legacy table is unchanged by this addition.

- Corrected-production polarized visibility fingerprints now accompany the
  six legacy zero-transport ablations. Separate unpatched-solver tests pin
  observations reproduced in both locked Python environments on macOS ARM,
  macOS x86-64 under Rosetta, and Linux x86-64 under Docker Desktop translation.
  Additional Nehalem legacy observations reproduce the pre-transport solvers;
  every historical legacy pin is retained. Unobserved runtime classes still
  fail explicitly with the existing fingerprint diagnostics.

- Direct RIME now transports catalogue polarization tangents into the
  operational apparent basis per source and time, in both point and HEALPix
  paths. Q/U rotate before coherency construction and Jones evaluation;
  spectral/RM evaluation precedes transport, and I/V remain unchanged.
  Polarized visibility values and their scientific fingerprints change.

- M-mode result backend provenance now reports actual NumPy CPU computation
  with ``compilation_used=False``, including when JAX is requested for output
  wrapping. The requested backend and resolved output precision/dtype remain
  recorded separately. RIME reporting is unchanged.

- M-mode source hashing now reads sibling modules from the installed package
  instead of assuming a repository checkout. Horizon-scan and enclosure
  manifests retain their canonical logical path labels and hash exact installed
  source bytes, so equal installations produce equal manifests across locations.
  Existing source hashing means this edit changes m-mode scientific fingerprints;
  persisted reference fingerprints need regeneration.

- ``Simulator.get_memory_estimate()`` now dispatches m-mode's resolved harmonic
  dimensions, sidereal sample count, and memory budget to its own estimator.
  The public dictionary preserves the seven components and scheduling metadata
  and adds total bytes and human-readable total. The host float64/complex128
  estimate is not rescaled by output precision. This is a scheduled-helper
  estimate, not a bound on the current production solver's peak memory.
- ``SkyModel.with_reference_frequency`` now rotates reference Q/U to the new
  wavelength as well as applying power-law scaling, preserving predicted
  polarization for sources with intrinsic rotation measure. The transform uses
  each source's old reference and the new reference actually stored at the
  configured precision. Sampled point spectra now retain their channel tables
  and fallback Stokes values unchanged when model-level reference metadata moves.
- The public m-mode path now rejects inputs its numerical pipeline does not
  consume, before frame certification or harmonic computation:
  ``mmode_public_jones`` rejects any nonempty optional chain or baseline Jones
  inventory; ``mmode_public_spectrum`` rejects sampled per-channel Stokes
  spectra, log-polynomial spectra, and nonzero intrinsic rotation measure.
  ``mmode_public_beam`` now recognizes the resolved full-efield FITS
  ``uvbeam_peak_common_v1`` normalization as well as ``beams.squint``. These
  ``UnsupportedConfigError`` checks run at ``run()`` after setup. Use ``rime``
  for these inputs; simple power laws, zero RM, scalar beams, and empty optional
  Jones inventories remain supported by m-mode. The supported numerical path
  is unchanged, but m-mode scientific fingerprints change because the existing
  frame certificate hashes the edited solver source.
- ``load_pyradiosky_file`` with a ``region`` now masks a point file's
  per-channel spectrum (``spectral_type="full"`` or ``"subband"``) exactly like
  its scalar columns. The region branch compared the filtered source count with
  the channel count, so a region that kept at least as many sources as there
  are channels raised ``spectrum has X sources, expected Y``.
- NEST-ordered HEALPix models now export: ``to_pyradiosky`` and ``save_skyh5``
  passed ``hpx_order="nest"``, which pyradiosky rejects (it accepts only
  ``"ring"`` and ``"nested"``), so every NEST ``HealpixData`` failed to
  serialize. ``load_pyradiosky_file`` / ``load_skyh5`` now keep a
  ``"nested"`` file's ordering and return a NEST ``HealpixData`` with the
  file's NEST ``hpx_inds`` instead of reordering it to RING, and a ``region``
  on such a load selects NEST pixels. A NEST model therefore round-trips
  through skyh5 with its values, ``hpx_inds`` and ordering unchanged.
- Combining point models (``prepare_sky_model`` / ``_combine_models`` with
  ``point_sources`` output, and the point pile of a hybrid model) no longer
  drops per-channel ``PointSpectrum`` tables. ``concat_point_sources``
  concatenates them exactly when every input carries one on an identical
  channel axis with the same Stokes tables; any other mix (only some inputs
  with a spectrum, different channel axes, or different Q/U or V tables) now
  raises ``PointSpectrumConcatError`` (a ``ValueError``) instead of silently
  falling back to the power law. Inputs without spectra are unaffected.
- ``realistic_foreground_sky`` options now either work or fail with a clear
  message: ``diffuse="pysm3"`` no longer raises ``TypeError`` on
  ``include_cmb`` (it is forwarded only to loaders that accept it, and
  ``include_cmb=True`` with PySM3 points to the ``c1`` component); a
  confusion layer whose ``confusion_dn_ds`` preset is calibrated at a
  different frequency than the bright catalog is rejected by the recipe with
  the two frequencies named, and an unknown preset is rejected before any
  loading; a list passed as ``bright_catalogs`` is rejected (exactly one
  catalog is loaded). The docstring no longer promises GSM2016: of the
  registered diffuse models only Haslam declares its source subtraction.
- ``execution.sky_loading.executor: auto`` no longer breaks guard-less user
  scripts. Process pools now use an explicit ``spawn`` context on every
  platform (previously the platform default: ``spawn`` on macOS, ``fork`` on
  Linux), and ``auto`` degrades to a thread pool whenever a spawned worker
  would re-execute a user ``__main__`` script or ``-m`` module, recording the
  reason in the ``LoaderExecutionRecord``. Before, a script without an
  ``if __name__ == "__main__":`` guard that loaded a diffuse, synthetic or
  file source (for example ``test_sources``) failed on macOS with
  ``SkyLoadAggregateError``. The ``radiosim`` command line now records an
  ``auto`` degradation to threads too; an explicit ``executor: process`` is
  still honoured and needs the guard. Measured on four pygdsm loads (nside
  128, 50 channels) threads took 26.1 s and a spawn process pool 27.7 s
  (serial 41.4 s).
- The ``elliptical_aperture`` beam was wrong off the principal axes. Both the
  runtime evaluator and ``elliptical_airy_voltage_pattern`` used the ellipse's
  polar radius ``1/sqrt(cos²φ/D_N² + sin²φ/D_E²)`` as the effective diameter;
  the Fourier transform of a uniform elliptical pupil is the Airy pattern of
  ``sqrt(D_N² cos²φ + D_E² sin²φ)``. Responses at ``φ = 0°`` and ``90°`` are
  unchanged; every other azimuth changes (at ``45°`` with ``D_N = 2``,
  ``D_E = 1`` the effective diameter moves from 1.265 to 1.581). A direct 2-D
  pupil integration now checks both implementations.
- ``execution.mmode.lmax`` below ``4`` is now rejected during config
  validation with ``mmode_truncation_check``, matching the design's
  ``4 <= lmax <= 4088`` range. The floor was ``2``: ``lmax = 2`` failed with an
  untyped ``ValueError`` after the expensive frame certificate, and
  ``lmax = 3`` ran to a ``MModeTruncationGateFailed``.
- The removed-field rejection for ``visibility.calculation_type`` names both
  registered strategies, ``'rime' or 'mmode'``, instead of claiming
  ``execution.simulator`` accepts only ``rime``.
- HEALPix sampling advice can no longer fail a run. A finely sampled BeamFITS
  grid (0.5° × 0.5° or finer) asked for a pixel finer than NSIDE 65536, which
  raised ``BeamSamplingDerivationError`` from ``Simulator.setup()`` even for a
  point-source run. The recommendation now clamps to 65536, sets the new
  ``BeamSamplingRequirement.recommended_nside_clamped`` flag (also in
  ``to_snapshot()``), and a HEALPix run's warning says the advice is clamped.
  Malformed or inconsistent beam state still raises.
- ``radiosim --config`` dropped the configuration provenance: it built
  ``Simulator(bundle.runtime)``, so its saved results carried a null
  ``configuration_source_json`` and a different ``provenance_sha256`` from
  ``Simulator.from_yaml()`` on the same file. Config mode now uses the new
  public ``Simulator.from_resolved(bundle)``, which replaces the private
  ``_from_bundle`` and keeps the same workflow-free provenance every classmethod
  entry point keeps. For one document, both paths now produce identical
  configuration provenance, ``scientific_sha256`` and ``provenance_sha256``.

Notes
^^^^^

- The constant chain terms act in the **celestial** tangent basis of each
  direction -- the basis the spin expansions use and the basis the direct RIME
  builds its coherency in -- and every mount-dependent tangent rotation belongs
  to the ``P`` term, exactly the identity for the shipped ``fixed`` and
  unspecified mounts. Constant coefficients on spin-weighted fields preserve the
  integrand's spin weight, keeping the spin-``±2`` quadrature spectrally exact.
  A ground-anchored, direction-dependent response would need a measured tangent
  transport; that is outside this scope, and transporting a *constant* matrix
  into the rotating local basis is the identity re-expression of a
  zenith-singular field rather than an alternative convention.
- ``MModeSimulator.supports_gpu`` remains ``False``: no end-to-end accelerator
  run of this solver has been measured, and the recorded
  ``host_harmonics_backend_native_dense_v1`` policy describes where the work
  runs -- Astropy frame work, IERS mapping, beam sampling, HEALPix geometry and
  both harmonic transforms are host-side NumPy for every backend, while only the
  dense per-``m`` contractions and time synthesis are backend-native -- rather
  than claiming an advantage. A polarized capability is not a speed claim.
- Truncation is gated, not assumed. Every production run executes a two-tier
  gate before any result exists. Tier 1a gates the harmonic pipeline at
  ``1e-8`` on a horizon-free cross-quadrature shell -- the same pipeline with
  the horizon factor removed, whose integrand is smooth and therefore
  spectrally exact. Tier 1b records the with-horizon shell, which no finite
  quadrature can make exact under the strict horizon and which is bounded by a
  reviewed per-fixture budget. Tier 2 reports the truncation deficit against
  the complete frozen-frame direct oracle, gated on strict monotone decrease
  across a quarter and a half of ``lmax`` with a quarter-to-full factor of at
  least two, and discloses it on the live result as ``result.solver.direct_gate``
  (it is not hashed or persisted). The deficit is never called agreement: the forward product reconstructs the band-limited
  transfer kernel, so for a delta sky it is exactly ``S*K_L(n_s)`` and the
  residual is a property of the method.

[0.4.0] - 2026-08-20
--------------------

Added
^^^^^

- Full-efield Jones response. A full-efield UVBeam file
  under the ``uvbeam_peak_common_v1`` normalization literal
  (mutually exclusive with ``beams.squint``, which requires an analytic
  beam) composes the generally full ``E = C^dagger J_native`` via the fixed
  real orthogonal chain-tangent conversion
  ``uvbeam_theta_phi_chain_tangent_v1``; Ludwig-3 remains a derived
  diagnostic, never the chain conversion, and IXR is a derived diagnostic
  with no configuration surface. ``BeamFileProvenance`` widens with
  ``None``-default fields so a scalar ``peak`` document stays
  byte-identical. The optional ``crossval`` environment's non-gating
  comparison against ``pyuvsim 1.4.0`` records agreement on the
  mechanism-free total-intensity and Stokes-V classes and a structured,
  mechanism-explained open disagreement on the ``Q``/``U``-carrying
  correlations through a cited ``pyradiosky`` coherency-sign defect; the
  fixture is compared against, never validated against. Strict typed
  rejection throughout; absent-block and scalar-``peak`` results stay
  byte-identical.
- Beam squint. ``beams.squint`` (Cotton/Uson exact
  arcsine frequency law, mechanical-feed ``+pi/2`` squint direction, mount
  field rotation at the resolved boresight) with the two native feeds
  sampling oppositely displaced scalar beams and the beam runtime composing
  the generally full ``E = C^dagger D_b C`` at the resolved beam dtype; for
  a circular receptor ``E`` commutes exactly with every real rotation.
  Strict typed rejection throughout; absent-block results stay
  byte-identical.
- Scalar aperture physics. ``beams.aperture_physics``
  (central blockage, support-leg shadow masks, Noll real unit-RMS Zernike
  surface heights) and the nested ``error_beam_diagnostic`` (separation-domain
  Ruze ensemble-power diagnostic, ``poisson_paired_pupil_separation_v1``)
  with strict typed rejection throughout.

Fixed
^^^^^

- **Linear polarization products now honor the declared east-X feed.**
  Sky brightness remains canonical
  ``(North, East)``, while the receptor term now applies the fixed permutation
  to ``(X=east, Y=north)``. At zero rotation, ``XX=(I-Q)/2``,
  ``XY=(U-iV)/2``, ``YX=(U+iV)/2``, ``YY=(I+Q)/2``, and ``XX-YY=-Q``.
  Ideal/scalar pure-I and ideal circular-output results are unchanged;
  polarized linear results and feed-asymmetric configurations change
  numerically. See
  :doc:`migration_guide`.
- **The linux-64-py311 characterization gate recognizes its second verified
  numerical class.** The runner was shown to produce two byte-stable classes,
  with NumPy AVX-512 dispatch and the OpenBLAS ``SkylakeX`` runtime core as the
  two contributing axes. Digest membership remains the primary gate;
  ``rtol=1e-12`` plus its absolute term remains the failure-path adjudication
  rule.
- **stokes_to_coherency broadcasts its inputs.** The four
  Stokes inputs now broadcast against each other under the usual NumPy
  rules, so ``stokes_to_coherency(np.ones(5))`` — array ``I`` with the
  scalar Q/U/V defaults — works instead of raising. Genuinely incompatible
  shapes still raise ``ValueError``. Previously valid inputs take the
  identical arithmetic path: broadcasting already-equal shapes is an
  identity view, so no result changes.
- **Console helpers print literal text.** The four
  ``print_success`` / ``print_error`` / ``print_warning`` / ``print_info``
  helpers in ``radiosim.utils.logging`` now escape Rich markup in the
  caller's message, so bracketed text — for example the model-name list in
  ``Simulator.setup()``'s offline pre-flight warning — prints as-is instead
  of being parsed (and silently eaten) as a markup tag. The ``RichHandler``
  installed by ``setup_logging()`` likewise renders logged messages literally
  (``markup=False``). Only the helpers' styled glyph prefixes remain markup.
- **Forced-offline runs stop before cache-tolerant download code.** An
  explicit ``execution.offline: true`` policy now raises the standard
  actionable ``ConnectionError`` even for loaders that normally permit a
  local-cache attempt. This prevents pygdsm or another third-party loader from
  entering download code on a cold cache. A naturally offline host still
  retains the previous warning-and-cache-fallback behavior.

Changed
^^^^^^^

- **Automatic backend selection is deterministic and import-free.** ``get_backend("auto")`` now asks only NumPy to honor the
  requested precision; it never imports or probes JAX and never selects Dask.
  Generic JAX uses the runtime-default device, while named ``cpu``, ``gpu``,
  and ``tpu`` requests and the direct accelerator aliases are strict and never
  fall back to CPU. Generic device-resource reporting no longer uses JAX as a
  fallback. The inherited ``VisibilitySimulator.supports_gpu`` value is now
  ``False``; ``RIMESimulator`` remains explicitly false, and ``True`` requires
  an end-to-end measured accelerator run.
- **Both solvers schedule the compiled contraction in bounded baseline
  chunks, and the JAX path buckets its source axis.** The single compiled
  per-``(time, frequency)`` contraction leaf is dispatched over bounded
  baseline chunks that never split or reorder the source axis, and the JAX
  path pads the source axis with zero-signal dummy sources to the next power
  of two so far fewer distinct source-axis shapes are compiled. NumPy and
  Dask production paths remain unpadded and byte-identical to their accepted
  values, and no scheduling choice enters ``scientific_sha256`` or public
  configuration. The isolated Linux ``gpu`` pixi environment landed with the
  same slice as readiness infrastructure only: it is not accelerator
  evidence, and JAX-CPU runs have been observed to be slower than NumPy.
- **The polarization-frame limitation is quantified.** RadioSim's operational
  apparent/equinox-of-date frame is a TETE-like ideal spherical construction,
  not an exact Astropy ``TETE`` transform or a full apparent-place model, and
  it omits transport of the catalogue ICRS polarization tangent basis into
  that frame. In a HERA-site, three-source, three-time fixture, the
  public source-to-zenith angle spans ``7.64484265255e-4`` to
  ``1.120043332414e-3`` radians, and an exact per-source/time correction
  reduces the direct linear-polarization residual from
  ``2.052050642874229e-3`` to ``2.400855498837282e-10``. Production behavior is
  unchanged, ``PrecisionConfig.ultra()`` does not add frame transport, and no
  all-sky or cross-platform accuracy claim is made.

Known limitations
^^^^^^^^^^^^^^^^^

Release notes that list capabilities without listing these would be
incomplete.

- Accelerator performance is undemonstrated. The accepted CPU work covers
  scheduling, deterministic selection, and readiness infrastructure only; the
  time and frequency axes remain host-side Python loops, every gating pixi
  environment's JAX is CPU-only, and JAX-CPU runs have been observed to be
  slower than NumPy. The accelerator leg is hardware-gated, and RadioSim
  publishes no GPU or TPU performance number.

[0.3.0] - 2026-08-02
--------------------

The result of an eight-stage remediation programme. Every section below is a
breaking change against ``0.2.0`` unless it says otherwise: RadioSim is
pre-v1.0, and under the policy in :doc:`contributing` a misleading API is
replaced rather than aliased. :doc:`migration_guide` gives the per-symbol and
per-key replacement for all of it.

Read the "Known limitations" section at the end before reading the capability
list: it names everything this release does *not*
do.

Added
^^^^^

- **Every Jones term now implements real physics.** The surviving terms became from names into mathematics: gains ``G`` and bandpass ``B``; polarization leakage ``D``,
  cross-hand phase and delay ``X``, instrumental delay ``Kd`` and cable
  reflection ``Rc``; parallactic rotation ``P`` with five mount types;
  ionosphere ``Z`` (dispersive phase, thin-shell slant mapping, ionospheric
  Faraday) and troposphere ``T`` (Saastamoinen or explicit zenith delay,
  simple or Niell mapping, opacity); and the two baseline-dependent terms
  ``M`` (closure error) and ``Q`` (time and bandwidth smearing), which apply
  by Hadamard product rather than through the matrix chain. Each carries a
  cited convention, documented units and signs, an analytic invariant test, a
  backend-parity case, and an effect-changes-visibility case. See
  :doc:`user_guide/jones_terms`.
- **A typed** ``jones:`` **configuration section**, one block per enabled
  term, resolved once into a frozen ``ResolvedJonesTerms`` that reaches the
  solvers as a typed parameter. Its absence reproduces the previous forward
  model bit for bit, and its fingerprint enters ``scientific_sha256``. There
  is no ``enabled: false``: delete the block, and a block whose resolved
  parameters make the term exactly the identity is rejected.
- **Direction-batched Jones evaluation.** ``JonesTerm.compute_jones_batch``
  returns ``(n_dir, 2, 2)`` for a direction-dependent term and ``(1, 2, 2)``
  for a direction-independent one, over a ``DirectionBatch``; both solvers
  call one shared ``evaluate_antenna_jones``.
- **Beam pointing offsets and Ruze surface efficiency.** ``beams`` gains
  per-antenna deterministic pointing offsets and a surface-error block, with
  ``ruze_power_efficiency()`` and ``ruze_voltage_factor()`` public in
  ``radiosim.core.beam.runtime``. 
- **An optional comparison against** ``pyuvsim 1.4.0``, in an optional
  ``crossval`` pixi environment that no gate runs.
- **One strict configuration contract.** A single Pydantic ``RadioSimConfig``
  with the sections ``instrument``, ``beams``, ``receptors``,
  ``baseline_selection``, ``sky_model``, ``obs_time``, ``obs_frequency``,
  ``visibility``, ``jones``, ``execution`` and ``workflow``; ``load_config()``,
  ``resolve_config()`` and ``dump_config()`` as the entry points; source-aware
  relative-path resolution; and a pre-flight validator that reports every
  error at once instead of the first.
- **One typed instrument source** with canonical identity, location, antenna
  positions, per-antenna diameters and deterministic provenance, plus typed
  baseline selection (``correlations``, ``length_filter``,
  ``azimuth_ranges_deg``) resolved by ``generate_resolved_baselines()`` and
  ``select_resolved_baselines()``.
- **A canonical beam system.** One ``BeamSystem`` covering analytic apertures,
  illumination tapers and BeamFITS handlers, with shared or per-antenna
  assignment for heterogeneous arrays, and observability as a helper on the
  ``Simulator`` rather than a second engine.
- **An immutable canonical result.** ``Simulator.run()`` returns a frozen
  ``SimulationResult`` carrying the ``(time, baseline, frequency,
  correlation)`` cube, its correlation labels and polarization basis, and two
  digests: ``scientific_sha256`` over the numbers and the physics inputs, and
  ``provenance_sha256`` over the run's environment. HDF5 schema ``4.0.0``,
  summary JSON, Measurement Set and UVFITS export, and atomic run-directory
  publication that leaves the previous run intact on any failure.
- **A receptor and polarization-basis contract.** A ``receptors`` section with
  per-antenna ``basis`` and static ``feed_rotation_deg``, one array-wide
  ``output_basis``, and ``linear_xy``/``circular_rl`` as the two canonical
  correlation coordinate systems.
- **Backend parity across NumPy, JAX and Dask.** Both solvers route their
  Jones chain, geometric phase, coherency construction, contraction and
  accumulation through the selected backend; exactly one kernel is compiled
  (the baseline-batched per-``(time, frequency)`` contraction, under JAX).
  Dask is bit-identical to NumPy and JAX-CPU agrees within ``rtol=1e-12``. The
  benchmark harness and its record schema landed with it.
- **A hybrid sky model.** One run may carry both point sources and a HEALPix
  map, with first-class sparse HEALPix support, physical-disjointness checks
  when models are combined, and NEST/RING ordering threaded end to end.
- **Executed documentation.** ``pixi run doctest`` runs the package's
  docstring examples, CI executes the shipped example script and the notebook,
  the Sphinx build runs under ``-W --keep-going`` with zero warnings, and
  ``tests/unit/test_tier8_release_acceptance.py`` scans the tracked prose for
  removed symbols, dead paths, unresolvable ``radiosim.`` names, stale
  configuration counts, uncited accelerator claims and non-existent
  ``pixi run`` tasks.
- **Declared network services.** ``get_required_services()`` reports every
  service a configuration will reach, including through a composite recipe, so
  the pre-flight's offline/online line is derived rather than guessed.

Changed
^^^^^^^

- **The canonical Jones chain order.** ``P`` moved sky-side of ``C``:
  ``J_p = H_p G_p B_p Rc_p Kd_p X_p D_p C_p E_p P_p T_p Z_p``, with ``K``
  applied separately. The previous order was wrong for a circular receptor,
  where it applied a real 2x2 rotation to the ``(R, L)`` pair. This affects
  only runs with ``jones.P`` enabled, which could not exist before it was
  implemented. See :doc:`migration_guide`.
- **Non-**\ ``fixed`` **mount types are accepted.** Receptor resolution used to
  reject every antenna whose ``mount_type`` was not ``fixed``, with a message
  that named a tier rather than a fix. An array whose feeds rotate now
  requires ``jones.P``, and an array whose feeds do not rotate rejects it;
  both messages name the fix.
- **The coherency matrix's Stokes** ``V`` **sign.**
  ``B = (1/2) [[I+Q, U+iV], [U-iV, I-Q]]`` (IAU). The previous form was the
  mirror image, so every circular-hand quantity in a run with non-zero ``V``
  changes sign. This is a numerical change to results, not a rename.
- **Correlation labels, the HDF5 schema and the reported basis** are data
  carried by the result rather than constants: a circular-receptor run reports
  ``("RR", "RL", "LR", "LL")``. HDF5 schema ``4.0.0`` and summary JSON
  ``1.1.0`` are the current formats.
- **Backend** ``auto`` **is a real selection strategy**: it returns JAX only
  when JAX reports a non-CPU device, and NumPy otherwise. It never selects
  Dask. ``RIMESimulator.supports_gpu`` is now ``False``, because no
  accelerator run has been measured.
- **Every FITS-beam fingerprint moved** when the beam runtime became
  canonical: peak normalization and interpolation are now applied in one
  place. A stored digest from ``0.2.0`` will not reproduce.
- ``LoaderDefinition.network_service: str | None`` **became**
  ``network_services: tuple[str, ...]``, with no compatibility shim. A
  composite recipe declares the union of the services it dispatches to;
  before the change it could declare neither, and the shipped
  ``configs/realistic_foreground_example.yaml`` reported no required service
  while making two real network calls. See :doc:`migration_guide`.

Removed
^^^^^^^

- **Twenty-six Jones classes**: every exported Jones term that returned the 2x2
  identity for every input, and could therefore be configured without changing
  anything, was removed rather than left as a scaffold. ``GeometricPhaseJones``
  became the ``geometric_phase()`` function (K is per-baseline),
  ``CrosshandPhaseJones`` was renamed ``CrosshandJones``, and the modules
  ``faraday``, ``wterm`` and ``element_beam`` are gone.
  :doc:`migration_guide` names the replacement for each. The nineteen remaining
  exports each declare ``term_status``, and every one of them reads
  ``"implemented"``.
- **The per-direction Jones evaluation methods**: ``JonesTerm.compute_jones``,
  ``JonesTerm.compute_jones_all_sources``,
  ``JonesChain.compute_antenna_jones``,
  ``JonesChain.compute_antenna_jones_all_sources``,
  ``JonesChain.compute_baseline_visibility`` and
  ``JonesBaselineTerm.compute_baseline_term`` are gone, replaced by the
  keyword-only batched ``compute_jones_batch`` and
  ``compute_baseline_factor``. :doc:`migration_guide` gives the per-method
  replacement.
- **jones_config solver parameter**: removed from every solver and simulator
  signature. It was an untyped dictionary hard-coded to ``None`` at the only
  production call site, and every term it could enable was one of the removed
  identity stubs. A typed ``jones:`` configuration section replaces it.
- **visibility.calculation_type**: removed before v1.0. It validated
  ``direct_sum`` and ``spherical_harmonic``, and nothing in the package read
  either value. The solver strategy is selected by ``execution.simulator``,
  whose accepted values are exactly the keys of the simulator registry. A
  document that still sets the key is rejected with removed-field guidance
  naming the replacement. See :doc:`migration_guide`.
- **The** ``numba`` **backend name and** ``NumbaBackend``. That backend never
  compiled a kernel and its ``mode="gpu"`` path validated a CUDA device and
  then ran NumPy; it is now ``DaskBackend``, selected as ``dask``.
  ``get_backend("numba")`` raises.
- **The four accelerator extras** ``gpu``, ``gpu-cuda``, ``gpu-rocm`` and
  ``tpu``, and the ``gpu`` packaging keyword. ``pip install
  radiosim[gpu-cuda]`` installed ``jax[cuda12]`` and delivered a package that
  has never executed on an accelerator. The JAX stack stays installable as
  ``pip install radiosim[jax]``; a device-named extra can return once
  accelerator measurements exist.
- **The split top-level configuration sections**: ``feeds``, ``compute``, and
  the boolean/parallel-list baseline keys (``use_autocorrelations``,
  ``only_selective_baseline_length``, ``trim_by_angle_ranges`` and their
  companions). Each is rejected with a message naming its typed replacement.
- ``generate_baselines`` **and the low-level beam classes** ``BeamJones``,
  ``AnalyticBeamJones``, ``FITSBeamJones``, ``BeamManager``,
  ``BeamFITSHandler`` and ``AntennaType``, together with the named beam types
  ``airy``, ``cosine``, ``exponential`` and ``short_dipole``.
- ``combine_models``, ``source_format`` **and** ``available_formats`` on the
  sky model, replaced by ``prepare_sky_model()`` and ``SkyModel.formats``, and
  ``run(n_workers=...)``, replaced by the ``execution`` worker policy.

Known limitations
^^^^^^^^^^^^^^^^^

Release notes that list capabilities without listing these would be
incomplete.

- Accelerator performance is undemonstrated. The time and frequency axes are
  host-side Python loops, coordinate transforms and beam interpolation are
  host-side by design, the JAX declared by every pixi environment is CPU-only,
  and JAX-CPU runs have been observed to be slower than NumPy. RadioSim
  publishes no GPU or TPU performance number.
- There is no spherical-harmonic or m-mode solver in this release.
  ``execution.simulator`` accepts exactly the keys of the simulator registry,
  which currently holds only ``rime``.
- The primary beam is scalar (``E = e·I2``). Polarized and cross-polar beams,
  beam squint, aperture blockage, Zernike aberrations and the Ruze error-beam
  decomposition are out of scope.
- RadioSim's local Stokes ``Q`` has the opposite sign to
  ``pyuvsim``/``pyradiosky``'s for the same sky, feed convention and mount. A
  local-basis axis-order swap that also flips ``V`` characterizes it; which
  convention is right is not established.
- After that basis swap, the local linear-polarization frame still differs from
  ``pyuvsim``'s by a fitted ``-0.0576`` degrees.
- One continuous-integration job (``linux-64``, Python 3.11) intermittently
  produces a second byte-stable scientific digest for the shipped
  configurations, with an unidentified discriminator.
- ``stokes_to_coherency`` does not broadcast its scalar ``Q``/``U``/``V``
  keyword defaults against a non-scalar ``I`` argument. No shipped solver path
  is affected.
- ``print_warning`` and its siblings in ``utils/logging.py`` leave Rich markup
  enabled on an interpolated message, so a caller-built string containing a
  ``[...]``-bracketed substring is silently dropped from the rendered output.

[0.2.0] - 2025-12-15
--------------------

Major release with package restructuring.

.. note::

   This entry is kept verbatim as the historical record of what was announced
   at the time. Two of its claims did not survive verification and are
   corrected above rather than edited here. The "Universal GPU acceleration"
   and "run on CPU or GPU" claims were never measured; ``RIMESimulator``
   reports ``supports_gpu = False``, the locked JAX is CPU-only, and RadioSim publishes no backend
   performance figures — see :doc:`user_guide/backends`. The
   "Complete 8-term Jones chain" listed six terms whose ``compute_jones()``
   returned the 2x2 identity for every input; they became real physics in a
   later entry, and the ones RadioSim does not model were deleted
   rather than kept as scaffolding.

Added
^^^^^

- **Package Structure**: Proper Python package installable via ``pip install radiosim``
- **GPU Support**: Universal GPU acceleration via JAX and Numba backends
  - NVIDIA (CUDA 12)
  - AMD (ROCm)
  - Apple Silicon (Metal)
  - Google TPU
- **High-Level API**: New ``Simulator`` class for easy notebook/script usage
- **Backend Abstraction**: Write once, run on CPU or GPU
- **Jones Matrix Framework**: Complete 8-term Jones chain
  - K: Geometric delay
  - E: Primary beam
  - Z: Ionosphere
  - T: Troposphere
  - P: Parallactic angle
  - G: Gain
  - B: Bandpass
  - D: Polarization leakage
- **Precision Control**: Granular control over numerical precision
  - Presets: ``standard`` (float64 component settings except float32 HEALPix storage), ``fast`` (mixed), ``precise`` (float128 on critical paths), ``ultra`` (maximum supported precision per path)
  - Per-component control for coordinates, Jones matrices, accumulation, output
  - float128/complex256 support on NumPy (platform-dependent)
  - Automatic fallback with warnings on unsupported backends
  - YAML configuration support in config files
- **Pydantic Configuration**: Type-safe configuration with validation
- **CLI Commands**: ``radiosim`` and ``radiosim-migrate``
- **Measurement Set I/O**: Export to CASA MS format for QuartiCal/WSClean
  - ``write_ms()``: Write visibilities to MS format
  - ``read_ms()``: Read MS files back into memory
  - ``ms_info()``: Quick metadata summary
  - Install with: ``pip install radiosim[ms]``
- **Test Suite**: 376+ tests covering unit, integration, and performance
- **CI/CD**: GitHub Actions with multi-Python, multi-OS testing
- **Documentation**: Sphinx documentation with autodoc

Changed
^^^^^^^

- Module structure reorganized into subpackages (``core/``, ``backends/``, ``api/``, etc.)
- Import paths changed from ``src.*`` to ``radiosim.*``
- ``file_format`` parameter renamed to ``format_type`` in antenna readers

Fixed
^^^^^

- Numerous bug fixes and performance improvements
- MWA antenna FITS file parsing
- Polarization support edge cases

[0.1.x] - 2024
--------------

Initial development releases.

Added
^^^^^

- Basic visibility calculation
- GLEAM and GSM sky models
- Analytic beam patterns
- Beam FITS file support
- Full polarization RIME
- Bokeh visualization
- HDF5 output

Migration
---------

See :doc:`migration_guide` for upgrading to ``0.5.0``. It records each
breaking change from ``0.2.0`` through ``0.5.0``, and the v0.1.x to v0.2.0
history as well.
