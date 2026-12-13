Compute Backends
================

RadioSim resolves a requested backend strategy before runtime setup. NumPy is
the deterministic default. JAX and Dask are optional; ``auto`` is a real
selection strategy, not a synonym for "keep the document value."

Available backends
------------------

.. list-table::
   :header-rows: 1
   :widths: 12 30 12 14 32

   * - Name
     - What actually executes
     - Device
     - Compilation
     - Notes
   * - ``numpy``
     - NumPy on the host
     - CPU
     - none
     - Always available; the reference every other backend is compared against.
   * - ``jax``
     - JAX/XLA
     - runtime default,
       or a strict request
     - one kernel
     - Generic JAX follows its runtime; named ``cpu``, ``gpu``, and ``tpu``
       devices never fall back.
   * - ``dask``
     - NumPy kernels on
       Dask arrays
     - CPU
     - none
     - Requires ``execution.dask.chunks``; renamed from ``numba`` before v1.0.
   * - ``auto``
     - NumPy on the host
     - CPU
     - none
     - Deterministic and import-free; it never probes JAX or selects Dask.

``execution.backend: numba`` and ``get_backend("numba")`` are removed. The class
behind that name never compiled a kernel: it called the same NumPy operations
the NumPy backend calls, so the name described a capability that did not exist.
It is now ``dask``, and the rename adds no compilation and no acceleration --
see :doc:`../migration_guide`.

The ``dask`` backend
--------------------

``backend: dask`` computes on Dask arrays: the solver builds one task graph and
it is computed once, when the cube is copied to the host. Until 2026-12 it did
not: the backend wrapped arrays only with a ``use_dask_arrays`` flag that
nothing in the package set, so ``backend: dask`` ran plain NumPy. The flag is
removed.

How the arrays are chunked is required, with no default, because it can change
results:

.. code-block:: yaml

   execution:
     backend: dask
     dask:
       chunks: whole_array  # or the largest chunk in bytes, e.g. 4194304

The same choice is ``SimulationOverrides(dask_chunks=...)``,
``--dask-chunks whole_array|BYTES`` on the command line, and
``get_backend("dask", chunks=...)``. ``execution.dask`` is refused with any
other backend. ``result.backend.actual_backend`` records it, for example
``dask-cpu[whole_array]`` or ``dask-cpu[max_chunk_bytes=4194304]``.

- ``whole_array``: every array the backend creates is one chunk, and a
  ``matmul`` or ``sum`` sees its operand as one chunk even when it was
  assembled from several (``numpy.stack`` of Dask arrays has one chunk per
  input).
- A byte limit: Dask's ``auto`` chunking under that ``array.chunk-size``. The
  two matrix axes of a ``matmul`` operand are always kept whole; every other
  axis, including the source axis that the contraction sums over, may be
  split, and a split sum is combined in Dask's order rather than NumPy's.

Measured on 2026-12-11 (M1 Max, NumPy 2.3.2, Dask 2025.7.0), through the public
``Simulator`` path, against a NumPy-backend run of the same document: 40-source
point, 40-source ``nside: 8`` HEALPix and the two-component hybrid fixture skies,
each unpolarized and polarized (fraction 0.3, ``V`` fraction 0.05), each without
and with a ``jones:`` block of ``G``, ``B``, ``D``, ``X``, ``Rc``, ``Kd``, ``M``
and ``Q`` (12 cases):

- ``whole_array`` and a 4096-byte limit: bit-identical in all 12 cases.
- A 64-byte limit: the 4 hybrid cases bit-identical (the hybrid fixture has 2
  point sources and an ``nside: 1`` map); the 8 point and HEALPix cases not,
  with ``max|dV| / max|V|`` from 2.3e-16 to 5.5e-16, the largest on the
  polarized point sky with the ``jones:`` block.

Other workloads are not covered by these numbers. Bit identity rests on Dask
calling the same NumPy function on the same values in the same order; a chunk
layout that splits a reduction breaks that, and only ``whole_array`` excludes it
by construction.

``auto`` selection
------------------

``auto`` never imports or probes JAX. It asks only NumPy to honor the requested
precision and never selects Dask. The resulting
``result.provenance.backend.actual_backend`` therefore names NumPy. Accelerator
inventory and JAX capability are explicit discovery operations, not hidden
selection side effects.

``float128`` narrows this further: JAX and Dask cannot honor it, so an explicit
``jax`` or ``dask`` request with ``float128`` is rejected during configuration
resolution, before the optional backend is imported. ``auto`` returns NumPy
only when NumPy can honor that precision; otherwise it raises
``BackendNotAvailableError`` rather than downgrading a dtype.

Configuration
-------------

.. code-block:: yaml

   execution:
     backend: numpy  # numpy | jax | dask | auto
     precision:
       preset: double
     # dask:          # required with backend: dask, refused otherwise
     #   chunks: whole_array

For a YAML document, a call-site override is explicit:

.. code-block:: python

   from radiosim import Simulator
   from radiosim.io.config_resolution import SimulationOverrides

   simulator = Simulator.from_yaml(
       "configs/config.yaml",
       overrides=SimulationOverrides(backend="auto"),
   )

Omitting the override preserves the document value. ``None`` is the only
no-override sentinel; ``auto`` never means "keep the document."

Direct backend API
------------------

.. code-block:: python

   from radiosim.backends import get_backend, list_backends

   print(list_backends())
   backend = get_backend("numpy")
   values = backend.asarray([1.0, 2.0, 3.0])
   print(backend.sum(values))

The backend factory constructs an explicit backend or resolves ``auto`` to
NumPy. ``list_backends()`` and ``get_backend_info()`` are explicit discovery
operations and may import and probe JAX; GPU and TPU plugin failures are
isolated so one does not erase the other's truthful availability.

``get_backend("jax")`` delegates device choice to the JAX runtime. Passing
``device="cpu"``, ``"gpu"``, or ``"tpu"`` makes that device a strict
requirement. The direct ``get_backend("gpu")`` and ``get_backend("tpu")``
aliases are strict too. An unavailable or broken runtime raises
``BackendNotAvailableError`` with the runtime failure retained as its cause;
there is no CPU fallback.

Generic :func:`radiosim.utils.device.get_device_resources` reports physical
hardware through platform APIs and vendor tools. It never imports JAX as a
fallback. JAX device discovery belongs to the explicit backend-discovery calls,
which keeps a minimal ``Simulator.setup()`` with ``backend: auto`` free of JAX
initialization.

Simulator accelerator capability
--------------------------------

The inherited :attr:`radiosim.simulator.VisibilitySimulator.supports_gpu`
value is ``False``, and both :class:`radiosim.simulator.RIMESimulator` and
:class:`radiosim.simulator.MModeSimulator` state the same value explicitly. A
simulator may return ``True`` only when an end-to-end accelerator run of that
exact implementation has been measured. None has been. ``MModeSimulator.supports_polarization`` is ``True``; that is a
statement about which sky the solver integrates, and carries no speed or device
claim of any kind.

The m-mode execution split
--------------------------

The m-mode solver records where its work runs as the literal
``host_harmonics_backend_native_dense_v1``, reported by
:attr:`radiosim.simulator.MModeSimulator.transform_execution_policy`. It is a
description, not an advantage:

- **Host-side NumPy for every backend.** Astropy frame work, the IERS mapping,
  beam sampling, HEALPix geometry, and both the scalar and spin harmonic
  transforms. NumPy is the scientific reference for all of them.
- **Backend-native.** Only the dense per-``m`` contractions and the time
  synthesis -- :func:`radiosim.core.mmode.solver.contract_per_m_block` and
  :func:`radiosim.core.mmode.solver.synthesize_time_series`.

:func:`radiosim.core.mmode.solver.solve_mmode` takes every cube of a run through
those two functions on the selected backend: the published cube and the ones the
truncation gate compares it with. The per-``m`` products are taken one signed
``m`` at a time, over blocks of channels and baselines no larger than
:func:`radiosim.core.mmode.solver.schedule_mmode_blocks` allows. Result
provenance names that backend as ``actual_backend`` with its ``device_kind``;
``actual_precision`` is float64, which the dense stages always use, and
``compilation_used`` is ``False``, because nothing of the m-mode solver is
compiled.

Measured on an Apple M1 Max, one cube of the dense stages alone (polarized
tables, ``mmax = lmax - 1``, ``2 * lmax + 17`` samples, best of the repeats after the
first call; random inputs, machine not idle):

.. list-table::
   :header-rows: 1
   :widths: 34 16 16 18 16

   * - ``lmax``, baselines, channels
     - NumPy (s)
     - JAX-CPU (s)
     - JAX-CPU, first call (s)
     - Dask, ``whole_array`` (s)
   * - 16, 3, 1
     - 0.010
     - 0.035
     - 3.0
     - 0.28
   * - 32, 45, 4
     - 0.058
     - 0.27
     - 3.7
     - 2.2
   * - 64, 45, 4
     - 0.20
     - 0.64
     - 7.2
     - 4.4
   * - 64, 190, 8
     - 1.2
     - 2.0
     - 11
     - not run

NumPy was the fastest in every case, and the dense stages are a small part of a
run, which takes seven or more such cubes and minutes of frame certificate. The largest
difference from NumPy was 1.4e-15 of the largest visibility for JAX and zero for
Dask. The same script on an x86-64 Linux machine gave the same order, and there
JAX on an RTX 3090 was slower still: 4.7 s for the largest case against 0.84 s for
NumPy. That times these two functions alone, not a run, so ``supports_gpu`` stays
``False``.

Harmonic geometry is computed in float64 and reference coefficients in
complex128; arrays are cast to the resolved accumulation dtype only before the
dense work, and the final cube uses the resolved output dtype. Complex128 on
JAX requires ``x64`` and fails **explicitly** if it is unavailable rather than
silently demoting to complex64.

Backend parity for the dense stages uses a fixed scale-aware predicate,
``rtol = 1e-12`` and ``atol = 1e-12 * max(1, max|reference|)`` against the NumPy
reference. A separately named complex64 row uses the wider ``rtol = 5e-5``,
``atol = 5e-6 * max(1, max|reference|)``; it is its own low-precision contract
and never substitutes for the complex128 one.

``contract_per_m_block`` takes a ``workers`` count that is clamped to the
frequency count, and assembles its blocks in canonical frequency order, so one
worker and many workers meet the same predicate. ``execution.solver.workers`` has
no effect on an m-mode run.

Backend performance of the m-mode solver remains a roadmap item; nothing here
licenses a speedup, accelerator support, or a performance gate for it.

The public m-mode path accepts point, Gaussian, HEALPix and hybrid skies with
every point spectrum the ``rime`` solver evaluates, scalar beams (aperture
physics included) and full-efield beams (the analytic ``short_dipole`` and
BeamFITS under ``uvbeam_peak_common_v1``), squint, pointing offsets, every
``receptors.frame``, and the Jones terms that are fixed to the antennas or to
the ground. At ``run()``, after setup but before solver computation,
typed ``UnsupportedConfigError`` issues refuse a Jones term that moves
(:ref:`the list <mmode-jones-scope>`), malformed source shapes
(``mmode_point_morphology_malformed``) and Gaussian sources too extended for
their tangent plane (``mmode_gaussian_extent``). Use ``rime`` for these inputs,
except a malformed source shape, which needs correcting. The two source-shape
refusals are checked by ``MModeSimulator.solve()`` rather than the solver, so a
direct ``solve_mmode()`` call bypasses them; see :doc:`configuration`.

Bounded m-mode memory
---------------------

``Simulator.get_memory_estimate()`` dispatches the resolved m-mode dimensions
and sidereal sample count to the strategy estimator. Its dictionary retains
``components``, ``logical_dimensions``, ``scheduled_dimensions``, the minimum
block size and requested budget, and adds ``total_bytes`` and ``total_human``.
The host float64/complex128 estimate uses ``precision_factor: 1.0`` even when
output precision is lower. This describes the helper schedule, not the current
production solver's peak memory.

:func:`radiosim.core.mmode.solver.schedule_mmode_blocks` is a deterministic
scheduler: it orders frequency, signed-``m`` and baseline blocks and takes the
largest block that fits ``execution.mmode.working_memory_bytes`` under a
component-by-component estimate. It never inspects free RAM and never reorders
blocks after an allocation failure, so the schedule is a function of the
declared budget alone. A run resolves it before any other work, so a budget below
one block is refused there, and contracts in blocks of its channel and baseline
extents: that bounds the transfer held on the backend at a time. It does not bound
the run's peak. The complete transfer is still built on the host, the harmonic
matrix it is summed from is taken in blocks of 256 MiB whatever the budget, and
the frame certificate, whose matrix holds one value per direction and horizon
scan boundary, usually needs the most.

:meth:`radiosim.simulator.MModeSimulator.get_memory_estimate` reports seven
components separately -- sky coefficients, quadrature directions and sampled
Jones fields, the optional per-antenna harmonic cache, the largest
baseline-transfer block, the retained m-mode visibilities, the time-domain
output and synthesis assembly, and the backend or native allocations that the
host estimate deliberately excludes -- beside the logical and scheduled
dimensions and a one-block minimum. A budget below that minimum is rejected
before allocation rather than discovered during it. The full-Stokes path scales
the packed axis by the four science fields ``("I", "+2", "-2", "V")``, so the
same budget schedules smaller blocks for a polarized sky than for a scalar one;
the covered work is identical either way.

The compilation boundary
------------------------

``ArrayBackend`` exposes two capability members: ``supports_compilation`` and
``compile``. The base implementations are ``False`` and the identity function,
so NumPy and Dask inherit "no compilation" without importing anything. The JAX
backend overrides them with ``True`` and ``jax.jit``.

Exactly **one** kernel is compiled --
:func:`radiosim.core.contraction.baseline_contraction`, the baseline-batched
per-``(time, frequency)`` contraction that turns the per-antenna Jones matrices,
the coherency matrices, the geometric phase, and the Gaussian envelope into one
``(B, 2, 2)`` block. It is the only place in RadioSim that calls
``backend.compile``. The uncompiled function stays the reference implementation
and is what NumPy and Dask always execute.

There is no separate "enable jit" switch. Compilation follows from
``execution.backend: jax`` and nothing else, because a backend that advertised
compilation and then did not compile would be another unfulfilled claim.

Two consequences of compiling this kernel, both measurable with
``pixi run bench``:

- **Retracing.** Both solvers mask sources and pixels by ``above_horizon`` at
  every time step, so the kernel's source axis changes size whenever the visible
  sky changes. XLA recompiles per distinct shape: the first call at a newly seen
  source count costs far more than a repeat call at the same count. A long
  observation whose above-horizon set changes at most steps will pay this
  repeatedly.
- **Working set.** The kernel materializes ``(B, S, 2, 2)`` antenna-Jones batches,
  so its peak host allocation grows with ``baselines x sources``, not with
  sources alone, and linearly in that product. Shipped configurations and the
  parity workloads use a handful of baselines, so this is invisible in normal
  use; a large array against a populated catalogue is not normal use.

Host-side stages
----------------

"Partially integrated" is not a useful disclaimer, so here is the complete list
of stages that run on the host regardless of the selected backend, and why:

- **Astropy coordinate transforms** (``ICRS`` to ``AltAz``, LST, parallactic
  geometry). Astropy is the accepted source of truth for coordinates; a
  hand-rolled device transform would be a scientific change disguised as a
  performance change.
- **Horizon masking.** A per-time-step selection of the visible source or pixel
  set, feeding the compiled kernel its source axis.
- **Planck brightness conversion** in the HEALPix solver, used only when a
  sky model explicitly selects ``brightness_conversion: planck`` (the default
  Rayleigh-Jeans conversion is a linear scalar factor). A nonlinear scalar
  transform of sky data, not a hot array operation; any Stokes-I pixel with
  ``T <= 0`` or a non-finite value is rejected up front.
- **FITS beam interpolation.** ``pyuvdata``'s ``UVBeam.interp``, which is
  host-side by nature.
- **HEALPix direction cosines.** Computed on the host from astropy output, then
  handed to the backend as a single array per time step.

Everything else in both solvers -- the Jones chain composition, the geometric
phase, the coherency construction, the contraction, and the accumulation -- goes
through the backend.

Benchmark position
------------------

``pixi run bench`` produces the benchmark records; none are committed to the
repository, so no benchmark record is quoted below. The Dask numbers are the
parity measurement and one orientation run, each named with its sample. What
the backend design, the parity tests and those runs establish is:

- Dask computes on Dask arrays whose chunks are NumPy arrays. Under
  ``chunks: whole_array`` it was bit-identical to NumPy in every case measured
  (see `The dask backend`_); a byte limit small enough to split the source sums
  was not. The benchmark harness's ``dask`` row runs ``whole_array`` and
  requires byte identity of each record.
- Dask is slower than NumPy at the sizes measured so far. One orientation run,
  not a benchmark (2026-12-11, M1 Max with other jobs running, load average
  14 to 18 on 10 cores; 2000-source point sky, 3 baselines, 3 channels, 20
  times; median of three ``Simulator.run()`` wall times): NumPy 0.12 s; Dask
  ``whole_array`` 1.33 s, 1 MiB chunks 1.36 s, 64 KiB chunks 1.57 s. Under
  Dask the solver builds the task graph and the graph is computed when the
  cube is copied to the host, so ``result.performance.solver_seconds`` counts
  the building (0.93 s in the ``whole_array`` run) and
  ``host_transfer_seconds`` the computing (0.33 s). The 64 KiB run differed
  from NumPy by ``max|dV| / max|V| = 2.1e-15``; the other two Dask runs were
  bit-identical.
- JAX-CPU is checked against NumPy within the tolerance
  ``|dV| <= atol + rtol*|V|``, ``rtol = 1e-12``,
  ``atol = 1e-12 * max|V|`` with ``max|V|`` the largest NumPy visibility
  magnitude, floored at the smallest normal float64 (2.2e-308) so that only an
  all-zero cube meets the floor. The atol is relative, so a faint workload is
  held to the same fraction of its peak as a bright one. Bit-identity is neither required nor
  asserted: XLA may fuse and reorder the source reduction.
- On CPU-only hosts, JAX has been observed to be slower than NumPy, most
  noticeably on small workloads where per-call dispatch dominates, and
  first-call compilation adds a one-off cost. This is not a defect: backend
  *correctness* parity and the compilation boundary are complete, but
  device-resident orchestration is not. The solver still drives its time and
  frequency axes from host-side Python, and coordinate transforms and beam
  interpolation still run on the host, so an XLA backend pays dispatch and
  transfer costs it cannot yet amortize.

**No accelerator has been exercised.** RadioSim publishes no GPU, TPU, or
distributed performance number, because none has been measured. A GPU claim
requires a real accelerator run.

Realistic-array workload
~~~~~~~~~~~~~~~~~~~~~~~~

Every other benchmark workload has two antennas and three baselines, so its
records measure dispatch overhead rather than an array. ``pixi run bench``
therefore also times ``mwa128_catalogue_point_sky``: the 128 MWA tiles of the
bundled ``antenna_layout_examples/1101503312_metafits.fits`` (8128 cross
baselines), a 100-source point sky drawn within 15 degrees of zenith from
``dN/dS ~ S^-1.6`` between 0.1 and 10 Jy with spectral indices normal around
-0.75 (spread 0.15) (fixed seed), 12 channels of 40 kHz around 150 MHz and 4
integrations of 8 s. Its cost is ``S x B x F x T = 3.9e7``
source-baseline-channel-time terms per call. It stays marked ``performance`` and
``slow`` and asserts only record completeness and parity, never a time.

One run (2026-12-11T21:42Z, Apple M1 Max, 10 cores, 64 GB, load average
about 5; the record ``output/benchmarks/20261211T214254Z-darwin-arm64.json``,
5 steady iterations each):

- NumPy: 4.78 s per call (median; range 4.74 to 4.85 s), about 120 ns per term;
  ``tracemalloc`` peak 197 MB. ``max|V| = 16.4``.
- JAX-CPU: 44.9 s for the first call, compilation included, then 16.1 s per call
  (median; range 16.0 to 16.3 s), 3.4 times the NumPy time.
  ``max|dV| = 5.3e-12`` against NumPy, inside the
  ``atol = 1.64e-11`` the relative rule gives at this ``max|V|``. Its
  ``tracemalloc`` peak (2.5 MB) does not count XLA's own buffers.
- The whole bench run (every workload, every backend, the m-mode record checks)
  took 222 s, with a peak RSS of 2.3 GB.

**Dask is not timed on this workload, and that is a stated limit.** One solve of
the same array with 100 sources drawn the same way (another seed), 16 channels
and 6 times (one ``calculate_visibility`` call per backend, timed to the
synchronized host copy; ``whole_array`` chunks; the same M1 Max with other jobs
running, load average falling from about 230 to 5) took 7351 s and 14.4 GB of
peak RSS. NumPy took 29.9 s and 0.84 GB, JAX-CPU 60.8 s (compilation included)
and 1.4 GB. All three gave ``max|V| = 20.04``. A Dask record needs seven such
calls. The Dask rows of the smaller workloads stay in every run and are
byte-identical to NumPy.

Reproducing the records
-----------------------

.. code-block:: bash

   pixi run bench

The performance tests are marked ``performance`` and ``slow``, so
``pixi run test`` filtered by ``-m "not slow"`` and CI both exclude them; they
never gate. They assert record completeness and correctness against NumPy --
never a time threshold, because a timing assertion on shared hardware is a
flake generator rather than a guarantee.

Each run writes ``output/benchmarks/<UTC timestamp>-<host tag>.json``, which is
gitignored. Every record states the hardware, the accelerator (or its absence),
the backend and its version, the full precision tree, the antenna, baseline,
source, pixel, time and frequency counts, setup versus steady-state timing,
compilation time, host-transfer time, peak host memory, and the correctness
tolerance against NumPy. A record missing any of these is a
``BenchmarkRecordError``, not a partial record.

Precision
---------

The phase path is ``float64`` under every precision setting and has no key:
the baseline vectors, the stored source positions and the solver's conversion
of them, the direction cosines, the phase argument and the phasor
(``complex128``). The keys that remain are all dispatched:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Key
     - What it sets
   * - ``default``
     - The compute precision outside the phase path (source flux and spectral
       arrays in the solver, Gaussian-envelope coefficients) and the beam
       evaluation dtype.
   * - ``accumulation``
     - The Jones chain and the sum over sources (point solver) or pixels
       (HEALPix solver) at each time and frequency, on every backend. The
       phase argument and its exponential are ``float64``; the phasor, the
       coherencies, Stokes I and the envelope are cast to this dtype before
       the sum, so ``single`` sums in ``complex64``.
   * - ``output``
     - The returned visibilities.
   * - ``sky_model.flux``, ``sky_model.spectral_index``, ``sky_model.healpix_maps``
     - Sky-model storage.

Presets are named by content:

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Preset
     - Content
   * - ``single``
     - ``float32`` compute, accumulation, output and sky storage; ``float64``
       phase path.
   * - ``mixed``
     - ``float64`` phase path and accumulation; ``float32`` compute, output and
       sky storage.
   * - ``double``
     - ``float64`` everywhere: compute, accumulation, output and sky storage,
       HEALPix maps included. The default when ``precision`` is omitted, and
       the default of every omitted key in a custom precision.
   * - ``extended``
     - ``float128`` compute, accumulation, output, flux and spectral index;
       ``float64`` HEALPix maps and phase path. ``float128`` exists only on the
       NumPy backend on platforms with an extended long double; a beam evaluated
       at ``float128`` needs ``complex256`` (analytic) and BeamFITS beams refuse
       it. Its ``complex256`` result can be saved only as summary JSON; HDF5,
       Measurement Set and UVFITS are refused before the run.

The names ``fast``, ``standard``, ``precise`` and ``ultra`` were replaced by
``mixed``, ``double``, ``extended`` and ``extended``; a document, an override or
``resolve_precision`` that still uses one is rejected with the replacement
named. The same message comes from ``PrecisionInput(preset=...)`` and from
looking up ``PrecisionConfig.standard`` or another old factory
(``AttributeError``). The ``coordinates`` and ``jones`` groups and
``sky_model.source_positions`` are rejected as removed fields, with guidance
naming what replaced them, in a document and in ``PrecisionInput``,
``PrecisionConfig``, ``SkyModelPrecision`` and an override dict.

Measured on one 1 Jy source at about 58 degrees altitude, east-west baselines,
150 MHz, one instant, against an exact phase (astropy geometry, mpmath phase):
the former ``fast`` preset was off by ``3.3e-4``, ``3.1e-3`` and ``3.3e-2`` rad
on 1, 10 and 100 km; ``mixed`` is off by at most ``2.7e-8`` rad on the same
baselines (its ``complex64`` output rounding), and ``double`` by at most
``2.2e-12`` rad.

A precision override replaces the complete precision tree; it is not deeply
merged with the document. Presets and custom leaves are mutually exclusive in
one value. Explicit JAX/Dask plus ``float128`` is rejected during configuration
resolution, before importing the optional backend.

Installation
------------

NumPy ships with the base installation. The Pixi environment of the
repository (``pixi install``, see :doc:`../installation`) also provides JAX
and Dask. RadioSim is not on PyPI: ``pip install radiosim`` installs a
different project of the same name.

The standard pixi gates declare a **CPU-only** ``jax``/``jaxlib`` so the
NumPy/JAX parity tests actually run rather than being skipped. The
isolated Linux ``gpu`` environment is readiness infrastructure with a strict
preflight; it is not an accelerator measurement. The device-named PyPI extras
``gpu``, ``gpu-cuda``, ``gpu-rocm`` and ``tpu`` were removed before ``0.3.0``:
RadioSim has measured no accelerator, so an installable extra
named for one advertised a capability this page explicitly does not claim. A
user with their own accelerator hardware installs the vendor's JAX wheel
directly, and nothing on this page changes when they do.
