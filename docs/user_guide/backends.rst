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
     - named in
       ``execution.jax.device``
     - the direct-sum contraction and the m-mode dense stages
     - Requires ``execution.jax.device``; ``cpu``, ``gpu`` and ``tpu`` never
       fall back, ``runtime_default`` follows the JAX runtime.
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

Measured on 2026-12-14 (M1 Max, NumPy 2.3.2, Dask 2025.7.0), through the public
``Simulator`` path, against a NumPy-backend run of the same document: 40-source
point, 40-source ``nside: 8`` HEALPix and the two-component hybrid fixture skies,
each unpolarized and polarized (fraction 0.3, ``V`` fraction 0.05), each without
and with a ``jones:`` block of ``G``, ``B``, ``D``, ``X``, ``Rc``, ``Kd``, ``M``
and ``Q`` (12 cases):

- ``whole_array`` and a 4096-byte limit: bit-identical in all 12 cases.
- A 64-byte limit: the 4 hybrid cases bit-identical (the hybrid fixture has 2
  point sources and an ``nside: 1`` map); the 8 point and HEALPix cases not,
  with ``max|dV| / max|V|`` from 1.1e-16 to 2.3e-16, the largest on the
  polarized HEALPix sky. With the running sum used before, it was 2.3e-16 to
  5.5e-16.

Other workloads are not covered by these numbers. Bit identity rests on Dask
calling the same NumPy function on the same values in the same order; a chunk
layout that splits a reduction breaks that, and only ``whole_array`` excludes it
by construction.

The ``jax`` backend and its device
-----------------------------------

A document that selects JAX names the device it computes on, with no default,
because the same document would otherwise run on the CPU on one machine and on a
GPU on another, and the two differ in the last bits (`First GPU run`_ measured
up to 1.8e-14 of the largest visibility at ``double``):

.. code-block:: yaml

   execution:
     backend: jax
     jax:
       device: gpu  # cpu | gpu | tpu | runtime_default
       device_index: 0  # required with gpu and tpu, refused otherwise

- ``cpu``, ``gpu``, ``tpu``: a strict requirement. When the process has no such
  device, ``Simulator.setup()`` raises ``BackendNotAvailableError`` before the
  sky is loaded or the solver runs; the run is never moved to another device.
- ``runtime_default``: the device the JAX runtime itself defaults to -- the GPU
  in a CUDA build such as the Linux ``gpu`` environment, the CPU otherwise. This
  is what ``backend: jax`` meant before the block existed. It must be asked for
  by name; nothing selects it for you.

``device_index`` says which device of the named kind runs, on a machine with
several. It is the JAX ``id`` of the device, the number in ``cuda:1``, not a
position in a list, and the rules have no default:

- **Required** with ``gpu`` and ``tpu``. GPUs in one machine can differ in type,
  memory and load, so which one runs is part of the request. Validation refuses
  the document (``jax_device_index_required``).
- **Refused** with ``cpu`` (the CPU backend computes on the first CPU device JAX
  reports, ``cpu:0``) and ``runtime_default`` (the runtime, not the document,
  picks that device): ``jax_device_index_forbidden``. Since ``mmode`` takes only
  ``cpu``, it refuses an index too, and ``execution.jax`` as a whole is refused
  with any backend other than ``jax``.
- **An id this machine does not have** is refused at ``Simulator.setup()`` with
  ``BackendNotAvailableError``, which lists the ids the runtime does report. It
  is never replaced by another device. A device that belongs to another JAX
  process, or two devices reporting the same id, are refused the same way.
  ``CUDA_VISIBLE_DEVICES`` renumbers the visible GPUs from 0, so the id is the
  one JAX reports inside the run's own environment.
- **A GPU that fails a probe run** is refused at ``Simulator.setup()`` too.
  Building a backend on a GPU (named, or reached through ``runtime_default``)
  compiles and runs one small elementwise kernel and one 2x2 product there. If
  the JAX runtime reports a failure (``jax.errors.JaxRuntimeError``),
  ``BackendNotAvailableError`` names the device, its compute capability and the
  first line of the runtime's message, at most 300 characters of it; the run
  is not moved to another device. In that line, a path that starts a word (at
  the start, or after a space, a quote, ``(``, ``[`` or ``=``) is shortened:
  under the Python environment (or its base), the home or the working
  directory, that prefix is replaced (``<python-prefix>``,
  ``<python-base-prefix>``, ``~``, ``<cwd>``), spaces included; any other
  absolute path of two or more components without spaces is cut to its last
  component. No other text is removed. A path is shown as it is when it follows
  any other character (such as ``:``, a backtick, ``<`` or ``{``). Outside those
  directories a path with a space is shortened only up to its first space: that
  part is treated as above and the rest stays (``/opt/x/My Dir/lib`` becomes
  ``My Dir/lib``). Windows backslash paths are left alone, and so are URLs,
  unless ``=``, ``(``, ``[`` or a quote inside one is followed by a path. One of
  those directories followed directly by ``.``, ``!`` or ``?`` is
  treated as any other path. The
  runtime's exception stays chained as ``__cause__`` with its original message,
  paths included, so a traceback shows them. Any other exception propagates as
  it is. The CUDA 13 build in the ``gpu``
  environment lists a GTX 1080 Ti (compute capability 6.1) and fails this probe
  with ``ptxas too old`` (see `GPU types in the homelab`_).

The same choice is ``SimulationOverrides(jax_device=..., jax_device_index=...)``,
``--jax-device cpu|gpu|tpu|runtime_default`` and ``--jax-device-index N`` on the
command line (config mode and ``radiosim simulate``), and
``get_backend("jax", device=..., device_index=...)``. A ``jax_device`` override
replaces the whole block, so an index the document gave its own device is not
carried over; a ``jax_device_index`` override alone replaces only the index of
the document's block and is refused when there is none. ``execution.jax`` is
refused with any other backend rather than ignored, including ``auto``, and a
``--backend`` override other than ``jax`` drops the document's block.

What has been tested: the selection, the refusals and the name in
``actual_backend`` are tested against mocked device lists of several GPUs and
TPU cores. No machine with more than one GPU has run it; the one measured GPU
(`First GPU run`_) was a single RTX 3090, so on real multi-GPU hardware the
index path is untested.

Where the refusal happens: validation (``radiosim validate``, ``load_config``)
checks the name only and never imports or probes JAX, so a ``gpu`` document
validates on a laptop. Whether the device exists is decided once, by the JAX
backend at setup, which is also where ``auto`` resolves to NumPy without
importing JAX. ``validate`` lists the device among the checks it leaves to
setup.

``result.backend.actual_backend`` names the device the run used, read from the
live JAX device rather than from the request, so it is the device the index
selected: ``jax-cpu-cpu:0`` or ``jax-gpu-cuda:0[NVIDIA GeForce RTX 3090]`` (platform,
device, and the hardware kind where it says more than the platform), and
``device_kind`` is its platform. The device does not enter
``scientific_sha256``; the resolved ``execution.jax`` block and
``actual_backend`` enter the provenance digest only. A document that does not
select JAX has no ``jax`` key in its echo, so its digests are unchanged.

With ``execution.simulator: mmode`` the device may only be ``cpu``. The m-mode
solver computes on NumPy on the host whatever backend is selected and the JAX
backend only receives the finished cube (see `The m-mode execution split`_), so
a ``gpu``, ``tpu`` or ``runtime_default`` setting would name a device the work
never ran on; it is refused as ``mmode_jax_device``. Use ``rime`` to compute on
an accelerator.

``configs/gpu_example.yaml`` is a complete document that selects the GPU (5
antennas, HEALPix ``nside: 64``, 17 channels, 10 times). On the RTX 3090 of
`First GPU run`_ (2026-12-16, one Slurm allocation of 20 CPUs with BLAS pinned to
one thread, three fresh processes per run) the whole CLI run, start-up, sky
load and HDF5 write included, took a median of 8.0 s in the first job, and 9.7
to 10.1 s (median 9.8 s) and 9.4 to 9.8 s in two later jobs on the same idle
node; with ``--backend numpy`` it took 17.2 s in the first job and 16.9 s in the
next one. The cause of the GPU difference between jobs was not found, so the GPU
run was 1.7 to 2.2 times faster here. The cubes differed by at most 2.3e-15 of
the largest visibility.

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
     # jax:           # required with backend: jax, refused otherwise
     #   device: cpu  # cpu | gpu | tpu | runtime_default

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

``get_backend("jax")`` requires ``device``. A bare ``get_backend("jax")``, or
``device=None``, raises ``JAXDeviceRequiredError`` (a ``ValueError``) naming the
four readings, ``"cpu"``, ``"gpu"``, ``"tpu"`` and ``"runtime_default"``, before
JAX is imported. ``"runtime_default"`` delegates the choice to the JAX runtime;
the other three are strict requirements, and ``"gpu"`` and ``"tpu"`` also need
``device_index``. The direct ``get_backend("gpu", device_index=...)`` and
``get_backend("tpu", device_index=...)`` aliases are strict too. ``JAXBackend``
takes the same keyword-only ``device`` and ``device_index``. An unavailable or
broken runtime raises ``BackendNotAvailableError`` with the runtime failure
retained as its cause; there is no CPU fallback. ``get_backend("auto")`` is
unchanged: NumPy, without importing JAX.

Generic :func:`radiosim.utils.device.get_device_resources` reports physical
hardware through platform APIs and vendor tools. It never imports JAX as a
fallback. JAX device discovery belongs to the explicit backend-discovery calls,
which keeps a minimal ``Simulator.setup()`` with ``backend: auto`` free of JAX
initialization.

Simulator accelerator capability
--------------------------------

``supports_gpu`` means one thing: ``True`` only for what was measured end to end
on a GPU -- a complete ``Simulator`` run through the JAX backend on a named GPU,
compared with NumPy and recorded. It is not a statement that a GPU-capable JAX
is installed or a device is present, not a speed claim, and it says nothing
about GPU types or problems that were not measured. Choosing a device
(``execution.jax.device``, ``device_index``) never sets it.

The inherited :attr:`radiosim.simulator.VisibilitySimulator.supports_gpu`
value is ``False``. A simulator may return ``True`` only when an end-to-end
accelerator run of that exact implementation has been measured.
:class:`radiosim.simulator.RIMESimulator` returns ``True`` for one NVIDIA GPU (see
`First GPU run`_), which is not a promise of speed.
:class:`radiosim.simulator.MModeSimulator` returns ``False``: it computes on
NumPy whatever backend is selected. ``MModeSimulator.supports_polarization`` is ``True``; that is a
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
``compilation_used`` says whether a compiled dense leaf ran.

On a backend that compiles (JAX), each of the two stages is one compiled leaf
shared by every solve in the process: the whole channel-and-baseline block of
one signed ``m`` is a single call, and the packed axis is zero-padded to the
largest width of the run's table so that every ``m`` uses one executable (a
solve traces each leaf once per block shape). The zero tail adds exact zeros;
XLA orders each sum its own way, so JAX is held to the parity predicate below,
not to bits. NumPy and Dask keep the per-channel route at each ``m``'s own width,
the reference arithmetic, unchanged.

Measured on compute04 (AMD Ryzen 9 5900X, x86-64 Linux, a Slurm allocation of
four cores with every numerical library at one thread), one cube of the dense
stages alone (polarized tables, ``mmax = lmax - 1``, ``2 * lmax + 17`` samples;
"steady" is the best of the repeats after the first call; random inputs, other
jobs running on the node):

.. list-table::
   :header-rows: 1
   :widths: 34 16 16 18 16

   * - ``lmax``, baselines, channels
     - NumPy (s)
     - JAX-CPU, steady (s)
     - JAX-CPU, first call (s)
     - Dask, ``whole_array`` (s)
   * - 16, 3, 1
     - 0.012
     - 0.019
     - 0.31
     - 0.39
   * - 32, 45, 4
     - 0.070
     - 0.084
     - 0.23
     - 4.0
   * - 64, 45, 4
     - 0.21
     - 0.36
     - 0.38
     - 6.4
   * - 64, 190, 8
     - 0.92
     - 2.4
     - 3.2
     - not run

NumPy was the fastest in every case, and the dense stages are a small part of a
run, which takes seven or more such cubes and minutes of frame certificate.
Dask was bit-identical to NumPy in every case. JAX differed from NumPy by at most
1.6e-15 of the largest visibility (4.6e-16 at ``lmax`` 16, 6.8e-16 at 32,
1.6e-15 at 64), within the ``rtol=1e-12`` parity predicate and not
bit-identical. In an earlier run of the same script on the same machine, made
before the dense stages were compiled, JAX on an RTX 3090 was slower still: 4.7 s for the largest case against 0.84 s for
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

The direct-sum solvers compile exactly **one** kernel --
:func:`radiosim.core.contraction.baseline_contraction`, the contraction,
batched over baselines, frequency channels and time steps, that turns the
antenna Jones matrices, the coherency matrices, the geometric phase, and the
Gaussian envelope into ``(B, F, 2, 2)`` visibilities, ``F`` counting the
channels of every time step in the call. The m-mode solver compiles its two
dense stages (above). ``core/contraction.py`` and ``core/mmode/solver.py`` are
the only places in RadioSim that call ``backend.compile``. The sum runs over sources only, so a
channel or time step computed in a batch is the same arithmetic as it is alone,
and the batching moves no NumPy or Dask ``whole_array`` bit. The
uncompiled function stays the reference implementation and is what NumPy and
Dask always execute.

On a CPU device the JAX backend reports
:attr:`~radiosim.backends.base.ArrayBackend.elementwise_2x2_contraction`, and
the contraction kernel it compiles writes the ``2x2`` products out entry by
entry, in the same association, instead of calling ``matmul``: XLA's CPU runtime runs a
batched ``2x2`` ``dot_general`` as one tiny matrix product per batch element,
nine times slower (see `JAX on a CPU`_). NumPy, Dask and a GPU keep ``matmul``,
and a GPU backend gets a kernel of its own, because ``compile_scope`` names the
formulation. The m-mode dense stages, the other compile site, have no ``2x2``
product and are compiled as written on every device; they key their leaves on
the same ``compile_scope``.

**The order of the sum over sources.** NumPy and Dask add the sources in pairs,
in an order their indices fix
(:func:`radiosim.backends.numpy_backend.folded_sum`): with ``h`` the largest
power of two below the count, source ``h + i`` is added to source ``i``, and the
``h`` results are folded the same way. The result does not depend on the memory
layout of the operands, and sources of zero weight appended to the axis do not
change it. ``numpy.sum`` reduced this axis, which is not the contiguous one, with
a running sum whose rounding grows with the source count. Measured against
``math.fsum`` of the same rounded terms, four baselines, unit Jones matrices,
Pareto fluxes and random phases, relative to each ``|V|``:

.. list-table::
   :header-rows: 1

   * - Sources
     - Running sum
     - Pairwise
   * - 4096
     - 3.7e-15
     - 1.1e-15
   * - 65536
     - 1.4e-14
     - 4.4e-16
   * - 1048576
     - 9.8e-14
     - 5.4e-16

JAX keeps XLA's own reduction, which stayed within 2.0e-16 on sums of 4096 to
1048576 nearly coherent terms on JAX-CPU.

There is no separate "enable jit" switch. Compilation follows from
``execution.backend: jax`` and nothing else, because a backend that advertised
compilation and then did not compile would be another unfulfilled claim.

Two consequences of compiling this kernel, both measurable with
``pixi run bench``:

- **Retracing.** Both solvers mask sources and pixels by ``above_horizon`` at
  every time step, so the kernel's source axis changes size whenever the visible
  sky changes. XLA recompiles per distinct shape: the first call at a newly seen
  source count costs far more than a repeat call at the same count. The
  executables are kept for the life of the process and shared by every solver
  call, ``Simulator`` and JAX backend in it, so a shape is compiled once. Counted
  from JAX's own compile events on four problems (3 or 7 antennas, 1 to 16
  channels, point and HEALPix), a repeated solve compiles nothing; before the
  kernel was shared it compiled once each time. ``jax.clear_caches()`` releases
  the executables.
- **Working set.** The solver splits the channels into blocks and each block
  into baseline chunks. One kernel call covers at most 131072
  baseline-channel-source triples on Dask and on JAX off a CPU, 65536 for JAX on a
  CPU (see `JAX on a CPU`_) and 4096 on NumPy (one whole baseline when that
  alone is more). NumPy allocates its temporaries on every
  call, and larger ones cost more time than the batching saves. The 4096 was
  swept on three problems on a Ryzen 9 5900X and one on an M1 Max, which prefer
  different values; 131072 was swept on eight on each machine (see
  `Effect of the time batch`_). A block is one channel on
  Dask, where batching only adds tasks to the graph, and elsewhere no more
  channels than fit in one kernel call for a single baseline. The gathered
  antenna Jones matrices and the phase are formed for one chunk only. What is
  held for a whole block are the per-antenna Jones matrices, at most ``2**20``
  of them (64 MiB at ``complex128``) unless a single channel needs more, and,
  for a run with flat-envelope Gaussian sources or ``jones.Q``, a real
  ``(B, F, S)`` envelope counted against the same limit. A ``jones.Q`` that
  smears the products of two feeds differently holds one more such array, also
  counted, and forms its ``(B, F, S, 2, 2)`` factor inside the kernel call;
  ``RIMESimulator.get_memory_estimate`` does not include either. The compiled kernel
  therefore sees up to two baseline-chunk sizes and up to two channel counts per
  source bucket, and compiles once for each combination.
- **Time steps.** Each time step is prepared on the host on its own. Consecutive
  steps with the same number of visible sources are contracted by one kernel
  call when all their baselines and channels fit in it, so only runs whose single
  step is small are affected. NumPy then fills the call. JAX takes at most four
  steps, and the largest such number that divides the run (or a solver worker's
  share of it), so that a shorter last block does not need a compilation of its
  own; a run of 17 steps is not batched. Dask takes one step.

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
  asserted: XLA may fuse and reorder the source reduction. Measured on 37
  ``double`` documents (M1 Max: point, HEALPix and hybrid skies, every optional
  Jones term, receptors, Gaussian sources, a tracked phase centre), the two
  differ by at most 7.1e-16 of the largest visibility. It was up to 9.1e-13 while
  the division of the baselines by the wavelength ran in the backend, where XLA
  multiplies by the reciprocal; the host now divides for every backend.
- Moving the channel axis into the kernel made JAX-CPU and Dask slower on some
  x86-64 problems and faster on others; see `Effect of the channel batch`_.
  Batching time steps as well gains little; see `Effect of the time batch`_.
- On CPU-only hosts JAX was slower than NumPy on every problem timed until
  row P2, mainly because XLA's CPU runtime ran the contraction's batched
  ``2x2`` matrix product one tiny product at a time. With the products written
  out elementwise, finer padding of the source axis and smaller calls, JAX-CPU
  with four CPU threads, against NumPy on one, is now faster in repeated solves
  on nine of the ten table problems (3.1 times at 37 antennas and 1000 sources
  on a Ryzen 9 5900X), and at 37 antennas over 16 channels and 10 time steps
  from 100 sources up, on one thread too. It is still slower
  on the smallest problem (7 antennas, 100 sources: 1.7 times the NumPy time),
  at 7 antennas and 1000 sources on one thread or, in one run on another sky,
  with a ``jones:`` block, at 37 antennas with 10 sources on one thread, and for one channel and one time step unless
  37 antennas, 1000 sources and four threads, where the solver prepares every time step, and evaluates
  each channel's Jones chain, from host-side Python, one JAX dispatch per array
  operation; the first call in a process also compiles. See `JAX on a CPU`_.
  Reusing repeated host-side work had already made small JAX-CPU problems 1.5
  to 3 times faster without changing a bit; see
  `Effect of the host-side reuse`_.

- One GPU has been measured, an NVIDIA RTX 3090. It is slower than NumPy on
  small problems and faster on larger ones; see `First GPU run`_. No other GPU,
  no TPU and no run on several devices has been measured.

First GPU run
~~~~~~~~~~~~~

The whole ``rime`` solver, host stages included, through JAX 0.10.2 on an NVIDIA
RTX 3090 (24 GB, driver 580.196.07), against NumPy and JAX-CPU on the same
machine, an AMD Ryzen 9 5900X. All three ran on 2026-12-14 in the same Slurm
allocation shape: all 20 CPUs Slurm manages on the node (the records count 24
logical CPUs) and one GPU, each in a fresh process from the locked Pixi ``gpu``
environment. The allocation was not exclusive: the node's desktop session runs
outside Slurm, and the load average before the jobs was 0.2 to 1.6. Times
are medians of five repeated solves in seconds, up to the finished cube on the
device. "First call" includes compilation. Every problem has 16 channels, 10
times, all correlations with autocorrelations and an analytic beam, at
``double`` precision. "GPU error" is the largest difference from NumPy divided by
the largest NumPy visibility.

.. list-table::
   :header-rows: 1

   * - Sky
     - Antennas
     - Sources or pixels
     - NumPy
     - JAX-CPU
     - GPU
     - NumPy / GPU
     - GPU first call
     - GPU peak memory, MB
     - GPU error
   * - point
     - 7
     - 100
     - 0.14
     - 0.87
     - 1.49
     - 0.10
     - 2.78
     - 90
     - 8.6e-16
   * - point
     - 7
     - 1000
     - 0.83
     - 1.55
     - 1.59
     - 0.52
     - 3.18
     - 114
     - 2.8e-15
   * - point
     - 37
     - 100
     - 1.73
     - 5.51
     - 6.79
     - 0.26
     - 8.61
     - 106
     - 8.6e-16
   * - point
     - 37
     - 1000
     - 15.1
     - 22.0
     - 8.04
     - 1.87
     - 9.98
     - 209
     - 2.8e-15
   * - point, polarized
     - 37
     - 1000
     - 22.2
     - 27.3
     - 8.41
     - 2.63
     - 10.7
     - 211
     - 2.6e-15
   * - point
     - 127
     - 1000
     - 163
     - 221
     - 38.8
     - 4.19
     - 40.5
     - 464
     - 2.8e-15
   * - point
     - 37
     - 10000
     - 140
     - 309
     - 30.4
     - 4.62
     - 31.6
     - 226
     - 6.8e-15
   * - point
     - 37
     - 100000
     - 1462
     - --
     - 210
     - 6.98
     - 208
     - 1292
     - 1.8e-14
   * - HEALPix
     - 19
     - 3072
     - 9.36
     - 15.4
     - 4.45
     - 2.10
     - 6.27
     - 214
     - 2.7e-15
   * - HEALPix
     - 19
     - 12288
     - 35.8
     - 61.4
     - 7.66
     - 4.67
     - 10.5
     - 263
     - 7.8e-15
   * - HEALPix
     - 19
     - 49152
     - 140
     - 224
     - 17.0
     - 8.25
     - 18.4
     - 216
     - 8.9e-15

The JAX-CPU column predates row P2, which made JAX-CPU 1.4 to 6.8 times
faster on these problems; see `JAX on a CPU`_. JAX-CPU was not run on the
100 000-source problem: at its pace on 10 000
sources (308 s against NumPy's 140) the seven solves of a record would have taken
about six and a quarter hours. That NumPy record took 1462 s per solve.

- **Small problems lose.** With 7 antennas the GPU takes 1.9 to 10 times as long
  as NumPy, and with 37 antennas and 100 sources 3.9 times. All nine workloads
  of ``pixi run -e gpu bench-gpu`` are slower on the GPU than on NumPy too: 2.9
  to 13 times on the eight with two antennas, and 7.40 against 5.26 s on the
  128-tile MWA one, which has 100 sources.
- **The gain grows with the number of sources.** Every antenna's Jones chain is
  launched from Python, one operation at a time, for each channel and time step.
  That costs about the same whatever the number of sources: with 37 antennas the
  GPU takes 6.8 s for 100 sources and 8.0 s for 1000. The HEALPix problems gain most:
  they have many pixels and only 19 antennas.
- **Compilation** adds 1.2 to 2.8 s to the first solve in a process on every
  problem but the 100 000-source one, whose first solve was shorter than the
  median of the five that followed (208 against 210 s), so no compilation cost
  can be read from it. Copying the cube to
  the host took at most 0.09 s and is not in the table.
- **Device memory is not the limit.** The solver contracts a bounded number of
  baseline-channel-source triples per call. The largest problem with a NumPy
  reference (37 antennas, 100 000 sources) peaked at 1.3 GB, and the largest of
  the set (127 antennas, 100 000 sources) ran in one solve of 2350 s with a peak
  of 3.6 GB. That one has no NumPy reference, which would take hours per solve, so it is not a
  benchmark record. JAX reserves three quarters of the device when it starts
  whatever it needs; the figures here are what its allocator handed out.
- **NumPy ran with one solver worker**, which is its fastest setting here: with
  ``execution.solver.workers`` at 5 and 10 the 1000-source problem with 37
  antennas took 24 and 51 s instead of 15.1. The GPU took 6.5 and 6.9 s instead of 8.0.
- **Call size matters little.** On the 1000-source problem with 37 antennas,
  32768, 524288 and 2097152 triples in a call took 12.6, 7.3 and 7.2 s, and the
  first call 14.5, 9.8 and 11.7 s; the default 131072 took 8.04 s and 9.98 s (the
  table). The three other sizes, and one or ten time steps in a block instead of
  four, which changed nothing beyond the spread, were measured one commit
  earlier (``36599b5e``), before ``matmul`` was set to full float32 precision;
  that change does not touch ``complex128`` arithmetic, and ``double`` results
  were byte-identical at both commits on JAX-CPU. The CPU values were kept.

*Precision.* ``double`` is native ``complex128`` on the GPU. Every result was
within the tolerance JAX-CPU is held to (``rtol = 1e-12``, ``atol = 1e-12 *
max|V|``): the problems above, the nine workloads, and 37 ``double`` documents
run through ``Simulator.run()`` that cover point, HEALPix and hybrid skies, every
optional Jones term, general and single feeds, Gaussian sources, a tracked phase
centre and three solver workers. There the largest error was 5.9e-15 of the
largest visibility, and every element was also within ``1e-12`` of its own NumPy
value. ``mixed`` (two documents) agreed to 5.9e-17. ``single`` differs from NumPy
``single`` by 5.1e-7 and 3.7e-7 of the largest visibility in two documents and by
2.0e-6 on the 1000-source problem with 37 antennas, where JAX-CPU differs by
1.9e-6. On that problem ``single`` is not faster than ``double`` (8.2 against 8.0 s).

*What* ``supports_gpu`` *covers.* :attr:`RIMESimulator.supports_gpu
<radiosim.simulator.RIMESimulator.supports_gpu>` is ``True`` for these runs: one
NVIDIA GPU, one process, the ``rime`` solver with analytic beams. BeamFITS beams
are interpolated on the host and were not run on the GPU.

These runs selected JAX's default device, which in the ``gpu`` environment is
the GPU; a document now says so with ``execution.jax.device: runtime_default``
or names ``gpu`` (see `The jax backend and its device`_). A ``cpu`` request
computes on the CPU even there. Until this measurement it stored its inputs on
the CPU and computed on the GPU while reporting ``cpu``.

To repeat the correctness checks on a machine with a GPU:

.. code-block:: bash

   pixi run -e gpu python -m pytest -m gpu tests/unit/test_backends

The tests marked ``gpu`` skip where JAX has no GPU.

GPU types in the homelab
~~~~~~~~~~~~~~~~~~~~~~~~

The homelab has three NVIDIA GPU types. On 2026-12-23 and 24 the RTX 3090 and
the GTX 1080 Ti were tried at one commit (``0490b6f2``) with the locked Pixi
``gpu`` environment (JAX 0.10.2 with its CUDA 13 plugin) on ``compute04``,
driver 580.196.07; the Quadro P600 was not tried. Only the RTX 3090 could be
measured. Every comparison below is NumPy against the GPU on the same host. The
benchmark records hold the commit, CPU model, platform, GPU name, precision and
JAX version, but not the host name, driver or CUDA version. The host and driver
are in the job logs kept beside the records (``logs/``, one per Slurm job, from
the job header and ``nvidia-smi``). The CUDA version is in none of them; the
``gpu`` environment's ``pixi.lock`` pins it (``nvidia-cuda-runtime`` 13.3.29,
``nvidia-cuda-nvcc`` 13.3.73).

.. list-table::
   :header-rows: 1

   * - GPU
     - Memory
     - Compute capability
     - Host, Slurm partition
     - Result
   * - NVIDIA GeForce RTX 3090
     - 24 GB
     - 8.6
     - ``compute04`` (AMD Ryzen 9 5900X), ``gpu-24gb``
     - measured, tables below
   * - NVIDIA GeForce GTX 1080 Ti
     - 11 GB
     - 6.1
     - ``compute04``, ``gpu-11gb``
     - not measured: the ``gpu`` environment cannot compile for it
   * - NVIDIA Quadro P600
     - 2 GB
     - 6.1
     - ``compute03`` (AMD 4700S), ``gpu-2gb``
     - not tried: same compute capability as the GTX 1080 Ti, and no RadioSim
       environment on that host

*GTX 1080 Ti.* JAX lists the card (``CudaDevice(id=0)``), but no compiled
operation runs on it. At ``0490b6f2`` a plain array operation, and a RadioSim
solve at ``double`` and at ``single``, failed with::

   ptxas does not support CC 6.1
   jax.errors.JaxRuntimeError: UNIMPLEMENTED: .../nvidia/cu13/bin/ptxas ptxas too
   old. Falling back to the driver to compile.

``Simulator.setup()`` passed and the run failed at the first compiled operation
of the solve. CUDA 13 no longer compiles for compute capabilities below 7.5, and
XLA's driver fallback (``--xla_gpu_unsafe_fallback_to_driver_on_ptxas_not_found``)
gives the same error. A matrix product fails earlier, in cuBLAS ("the function
requires an architectural feature absent from the device"). The card is now
refused at ``Simulator.setup()`` (see `The jax backend and its device`_). No
benchmark record exists for it: the harness writes none for a run that did not
finish. Measuring a Pascal card would need a JAX build for CUDA 12, which the
locked environment does not carry.

*Quadro P600.* Not tried: nothing was run on it. It has the same compute
capability as the GTX 1080 Ti, and NVIDIA's CUDA 13 no longer compiles for
compute capabilities below 7.5, so it is not expected to run with the ``gpu``
environment either; that is an inference, not a measurement. ``compute03`` has
no Pixi or RadioSim environment, and installing one there was outside this
measurement.

*RTX 3090.* The whole ``rime`` solver, host stages included, measured as in
`First GPU run`_ but at the later commit, with the same problems: 16 channels,
10 times, all correlations with autocorrelations, analytic beams. NumPy and the
GPU ran in the same Slurm allocation shape on ``compute04`` (all 20 CPUs Slurm
manages there and the one GPU, not exclusive; the node's desktop runs outside
Slurm; one-minute load average 1.0 to 1.8 at job start, 1.82 for the
100 000-source job). Each (problem, backend, precision) ran in a fresh process,
and the five solves of its median ran one after another in that process.
GPU timings may depend on the CPUs given to the job and on the node's load; these
records were taken with 20 CPUs at a one-minute load of 1.0 to 1.8, and the size
of that dependence was not measured.
Times are medians of five solves in seconds, up to the finished cube on the
device; the spread between the fastest and slowest of the five is at most 4.8
per cent. "First call" includes compilation. "Error" is the largest difference
from NumPy at the same precision, over the largest NumPy visibility.

.. list-table::
   :header-rows: 1

   * - Sky
     - Antennas
     - Sources or pixels
     - NumPy, double
     - GPU, double
     - NumPy / GPU
     - GPU first call
     - GPU peak memory, MB
     - GPU error, double
     - NumPy, single
     - GPU, single
     - NumPy / GPU
     - GPU error, single
   * - point
     - 7
     - 100
     - 0.146
     - 1.45
     - 0.10
     - 2.88
     - 90
     - 1.4e-16
     - 0.154
     - 1.48
     - 0.10
     - 7.7e-08
   * - point
     - 7
     - 1000
     - 0.827
     - 1.49
     - 0.55
     - 3.19
     - 114
     - 3.3e-16
     - 0.845
     - 1.5
     - 0.56
     - 1.8e-07
   * - point
     - 37
     - 100
     - 1.73
     - 6.74
     - 0.26
     - 8.57
     - 106
     - 1.6e-16
     - 1.79
     - 6.78
     - 0.26
     - 7.9e-08
   * - point
     - 37
     - 1000
     - 15
     - 8.03
     - 1.87
     - 10
     - 209
     - 3.5e-16
     - 15.3
     - 8.06
     - 1.89
     - 1.8e-07
   * - point, polarized
     - 37
     - 1000
     - 21.9
     - 8.32
     - 2.63
     - 10.7
     - 211
     - 2.7e-16
     - 22.7
     - 8.46
     - 2.68
     - 1.5e-07
   * - point
     - 127
     - 1000
     - 163
     - 39.3
     - 4.16
     - 40.9
     - 464
     - 3.4e-16
     - 165
     - 40.3
     - 4.10
     - 1.8e-07
   * - point
     - 37
     - 10000
     - 130
     - 30.2
     - 4.30
     - 31.6
     - 226
     - 1.9e-16
     - 134
     - 31.7
     - 4.24
     - 1.0e-07
   * - point
     - 37
     - 100000
     - 1415
     - 213
     - 6.64
     - 212
     - 1292
     - 3.1e-16
     - 1307
     - 211
     - 6.18
     - 1.7e-07
   * - HEALPix
     - 19
     - 3072
     - 9.32
     - 4.28
     - 2.18
     - 6.24
     - 214
     - 2.6e-16
     - 9.77
     - 4.41
     - 2.22
     - 1.4e-07
   * - HEALPix
     - 19
     - 12288
     - 34.4
     - 7.53
     - 4.57
     - 10.5
     - 263
     - 4.2e-16
     - 36.2
     - 7.67
     - 4.72
     - 3.4e-07
   * - HEALPix
     - 19
     - 49152
     - 132
     - 16.7
     - 7.87
     - 18.6
     - 216
     - 2.3e-16
     - 137
     - 17.2
     - 7.96
     - 1.3e-07


On 100 000 sources the first solve was no longer than the median (212 against
213 s at ``double``), so no compilation cost can be read from it, as before.

- **Against the first run** (`First GPU run`_, ``d1f453bb``, same card and
  problems). The GPU times are within 2.3 per cent except 7 antennas with 1000
  sources (6.4 per cent faster now) and HEALPix ``nside`` 16 (3.8 per cent
  faster). NumPy is within 1.1 per cent except 10 000 sources and ``nside`` 32
  and 64 and 100 000 sources, where it is 7.3, 3.9, 5.9 and 3.2 per cent
  faster now, so those speed-ups shrink: 4.3 instead of 4.6 at 10 000 sources,
  4.6 instead of 4.7 at ``nside`` 32, 7.9 instead of 8.3 at ``nside`` 64, 6.6
  instead of 7.0 at 100 000 sources. The ``double`` errors are
  smaller: at most 4.2e-16 of the largest visibility, against 8.6e-16 to
  1.8e-14 on the same problems before.
- **Small problems still lose** by the same factors: 0.10 with 7 antennas and
  100 sources, 0.26 with 37 antennas and 100 sources.
- **``single`` is not faster** than ``double`` on this GPU (8.06 against 8.03 s on
  1000 sources with 37 antennas). It differs from NumPy ``single`` by 7.7e-8 to
  3.4e-7 of the largest visibility, which is float32 round-off; those records
  report ``within_tolerance`` false against the ``1e-12`` tolerance, as
  expected, and are complete.
- **Device memory** peaked at 1.3 GB (100 000 sources, ``double``; 0.64 GB at
  ``single``), about 5 per cent of the card.

``pixi run -e gpu bench-gpu`` at the same commit on the same card: 23 tests
passed. Every workload of both documents is still slower on the GPU than on
NumPy: 2.4 to 3.4 times on seven of the eight
two-antenna workloads and 1.26 times on the 4096-source one (2.9 to 13 before),
7.39 against 5.28 s on the 128-tile MWA workload (7.40 against 5.26 before), and
1.4 to 2.8 times on the thirteen newer-term rows. Every GPU record there is
within the tolerance.

Effect of the channel batch
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The kernel used to take one channel per call. The table gives the time of a
repeated solve with the channel batch over the time without it, so a value above
1 is a slowdown. AMD Ryzen 9 5900X (x86-64), reserved node, 2026-12-13, point
skies with autocorrelations; each value is the median ratio of three alternating
pairs of runs. "One core" means the process and XLA held to a single core; "all
cores" leaves XLA's threading at its default on 20 hardware threads. A dash was
not measured.

.. list-table::
   :header-rows: 1

   * - Antennas
     - Sources
     - Channels
     - Times
     - NumPy, one core
     - JAX-CPU, one core
     - JAX-CPU, all cores
     - Dask ``whole_array``, one core
   * - 7
     - 100
     - 5
     - 2
     - 0.97
     - 0.98
     - 1.00
     - 1.26
   * - 7
     - 100
     - 16
     - 10
     - 0.96
     - 0.91
     - --
     - 1.12
   * - 7
     - 1000
     - 9
     - 2
     - 1.03
     - 1.05
     - 0.98
     - --
   * - 7
     - 1000
     - 16
     - 10
     - 0.98
     - 1.26
     - --
     - --
   * - 14
     - 100
     - 65
     - 2
     - 1.03
     - 1.01
     - 0.84
     - 1.18
   * - 19
     - 1000
     - 16
     - 10
     - 0.85
     - 0.74
     - --
     - --
   * - 37
     - 100
     - 5
     - 2
     - 1.02
     - 1.19
     - 1.02
     - --
   * - 37
     - 100
     - 16
     - 10
     - 1.06
     - 1.10
     - --
     - --
   * - 37
     - 200
     - 9
     - 2
     - 0.87
     - 1.17
     - 0.82
     - --
   * - 37
     - 200
     - 65
     - 2
     - 0.99
     - 1.08
     - 0.85
     - --
   * - 37
     - 1000
     - 1
     - 10
     - 0.93
     - 1.04
     - --
     - --
   * - 37
     - 1000
     - 16
     - 10
     - 0.97
     - 0.94
     - --
     - --
   * - 37
     - 1000
     - 64
     - 10
     - 0.97
     - 0.85
     - --
     - --
   * - 91
     - 100
     - 5
     - 2
     - 0.97
     - 0.99
     - 0.71
     - --
   * - 91
     - 1000
     - 16
     - 10
     - 0.98
     - --
     - --
     - --

The three pairs agree within 0.09 except on one core for JAX-CPU at 7 antennas,
1000 sources and 9 channels (1.03 to 1.21), 19 antennas (0.73 to 0.86), 37
antennas with 200 sources and 65 channels (1.08 to 1.25), and 37 antennas with
1000 sources and 16 channels (0.74 to 1.06). An earlier measurement of the seven
2-time problems on the same node gave 1.25 for JAX-CPU at 7 antennas and 1000
sources, and 0.84 for NumPy at 37 antennas, 100 sources.

The two rows with 37 antennas and 200 sources are not settled on one core. A
second job on the same node, which timed the problems in another order and only on
JAX-CPU, gave 0.83 for 9 channels and 0.72 for 65, against 1.17 and 1.08 in the
table; for the other five 2-time problems it gave 0.97 to 1.22, slowest again for
7 antennas with 1000 sources and 37 with 100. The time depends on how often the
process returns memory to the system and faults it back in, which depends on what
it ran before. That job also swept the JAX call size from 4096 to 131072 triples.
32768 was as fast as 131072 or faster on five of the seven problems, with far
fewer page faults on those that fault, and slower for 7 antennas with 1000 sources (0.35 against
0.32 s); on 65 channels with 37 antennas the two rounds disagreed. The call size
was left at 131072.

The first JAX-CPU call also compiles, and it is what a single run pays. On one
core it fell from 11.1 to 2.7 s for 91 antennas and 100 sources, and rose from
1.6 to 2.9 s and from 6.9 to 10.8 s for the two problems with 65 channels.

On an Apple M1 Max shared with other jobs, JAX-CPU gained on all four problems
tried (7 to 91 antennas, 0.58 to 0.80), NumPy took 0.74 to 0.97, and Dask took
0.95 and 1.23; the spread between pairs there was up to 0.5.

Effect of the time batch
~~~~~~~~~~~~~~~~~~~~~~~~

The kernel used to take the channels of one time step. It now also takes several
steps in one call when they fit, and JAX joins its input arrays sixteen at a
time instead of all in one operation, which changes every JAX run. The table
gives time after over time before, as above: above 1 is slower. AMD Ryzen 9
5900X, reserved node, 2026-12-14, point skies with autocorrelations, the median
ratio of three alternating pairs, every sample in a fresh process. "One core" and
"all cores" are as in the previous table. The three pairs agree within 0.08.

.. list-table::
   :header-rows: 1

   * - Antennas
     - Sources
     - Channels
     - Times
     - Steps in a JAX call
     - NumPy, one core
     - JAX-CPU, one core
     - JAX-CPU, all cores
     - First JAX-CPU call, one core
   * - 2
     - 10
     - 2
     - 60
     - 4
     - 0.94
     - 0.91
     - 0.91
     - 1.08
   * - 7
     - 100
     - 2
     - 17
     - 1
     - 1.00
     - 1.00
     - 1.00
     - 1.06
   * - 7
     - 100
     - 2
     - 60
     - 4
     - 1.00
     - 0.96
     - 0.99
     - 1.11
   * - 7
     - 100
     - 5
     - 2
     - 2
     - 1.00
     - 1.00
     - 1.19
     - 1.09
   * - 7
     - 100
     - 5
     - 60
     - 4
     - 0.99
     - 1.00
     - 1.02
     - 1.09
   * - 7
     - 1000
     - 9
     - 20
     - 1
     - 1.00
     - 0.87
     - 0.94
     - 0.91
   * - 14
     - 100
     - 65
     - 10
     - 1
     - 1.00
     - 0.87
     - 0.98
     - 0.81
   * - 37
     - 100
     - 2
     - 60
     - 1
     - 1.00
     - 0.84
     - 0.94
     - 0.87
   * - 37
     - 100
     - 5
     - 20
     - 1
     - 1.00
     - 0.92
     - 0.95
     - 0.90
   * - 37
     - 200
     - 9
     - 10
     - 1
     - 1.00
     - 0.73
     - 0.95
     - 0.77
   * - 91
     - 100
     - 5
     - 10
     - 1
     - 0.99
     - 1.00
     - 0.96
     - 0.70

**Batching the time axis itself gains little.** It only acts where a block holds
more than one step. There a repeated JAX-CPU solve took 0.91 to 1.00 of the time
on one core and 0.91 to 1.02 with all cores, except the two-step run (1.19 in the first
measurement; a second on the same node gave 1.00 to 1.06, and 0.95 for the first call); the first call is
8 to 11 % slower, because larger shapes are compiled. Evaluating each antenna's
Jones chain, one array operation after another, dominates such runs: in a profile
of the 7-antenna, 5-channel, 60-step problem on an Apple M1 Max it took 1.5 of
2.4 s, and the contraction and phase together 0.2 s.

**The larger JAX-CPU gains come from joining arrays in groups.** They are on
problems whose blocks hold one step. XLA compiles one program per argument
count: joining the arrays of a 60-step block, up to 2100 in one operation, took
2.9 s to compile on the M1 Max.

- Row for row, NumPy is unchanged (0.99 to 1.00) except for the two-antenna run,
  where one call takes all 60 steps: 0.94.
- Dask ``whole_array``, two problems, one core: 0.98 and 0.99. It contracts one
  step and one channel per call as before.
- Eight larger problems on the same node (1000 sources, or 100 sources and 16
  channels; 10 times): NumPy 0.99 to 1.00. JAX-CPU on one core, seven of them:
  0.80 to 0.97. Two of those are not settled: the pairs spread from 0.73 to 1.07
  for 37 antennas with 1000 sources and 16 channels, and from 0.79 to 1.14 for 19
  antennas.
- Three more four-step problems there, JAX-CPU on one core: 0.95 for 4 antennas,
  500 sources and 60 times, 0.98 for 2 antennas, 4096 sources and 4 times (a
  second measurement on the same node gave 1.00 to 1.04, about 1.02, and with
  all cores 1.08 to 1.17), and
  1.01 for 2 antennas, 4000 sources and 60 times. Their first calls are 15, 9 and
  11 % slower.
- Apple M1 Max shared with other jobs, the problems of the table, XLA on one
  thread or on its default: JAX-CPU 0.88 to 0.98 on the three 60-step problems
  that batch steps and 0.99 to 1.02 on the other eight; NumPy 0.94 to 1.02; the
  first call is 7 to 8 % and 12 to 13 % slower on the two with 7 antennas.
- ``pixi run bench`` on the M1 Max, two runs of each commit in alternation. On
  JAX-CPU ``point_scaled_4096_sources_4times`` is slower, 0.097 and 0.098
  against 0.087 and 0.088 s, and the first call of ``point_polarized_2times``
  takes 0.52 and 0.53 s against 0.25 and 0.28 s. The first call of the 128-tile
  workload below takes 12.4 and 12.5 s against 13.7 s in both runs; its repeated
  calls did not change beyond their spread on NumPy (4.6 and 4.7 against 4.5 and
  4.6 s) or JAX-CPU (11.4 and 11.7 against 11.5 and 11.8 s).
- At the commits of this section a repeated JAX-CPU solve was still slower
  than a NumPy one on every problem
  timed on either machine.
- The repeated JAX-CPU times in this section each contain one compilation of the
  kernel, because every solve then compiled it again. Sharing it took a repeated
  solve from 0.062 and 0.068 to 0.026 s (3 antennas, 30 sources, 2 channels, 1
  time), 0.215 and 0.210 to 0.135 and 0.162 s (7 antennas, 300 sources, 5
  channels, 3 times), 0.554 and 0.545 to 0.487 and 0.482 s (the same, polarized,
  16 channels) and 0.256 and 0.252 to 0.197 and 0.185 s (``nside: 8`` HEALPix);
  medians of five, two processes each, M1 Max.

The sizes were chosen by sweeps on both machines. *Steps in a JAX call*, 1 to 60
on five problems: 3 or 4 were fastest, or within 1 % of it, on the 60-step runs
other than the two-antenna one. There the sweep found all 60 at once 2 % faster on
the Ryzen and 5 % on the M1 Max, with a first call 19 to 20 % slower; a second
measurement on the Ryzen found 60 steps 16 % slower than four (0.466 against
0.400 s, repeated solve), so the cap of four does not rest on that sweep alone. A number that leaves
a shorter last block costs a second compilation, 0.04 to 0.07 s on the 17-step
run, as much as the batching saves or more. When these sweeps were made every
solve paid it; now only the first solve of a process does, and the rule has not
been swept again. The peak resident memory
added by a 7-antenna, 5-channel, 60-step run on the Ryzen was 118 MB with 1 step in a call, 133
with 2, 155 with 3, 172 with 4, 261 with 8, 287 with 16 and 310 with 60 (medians
of three).
*Triples in a JAX call*, 8192 to 131072 on eight problems: 32768 against 131072
takes 0.81 to 1.04 of the time on the Ryzen but 1.03 to 1.10 on six of eight on
the M1 Max, so 131072 was kept for both. A run with 91 antennas on the Ryzen
would take 0.81 of the time, and 155 instead of 225 MB, with 32768.

Effect of the host-side reuse
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Both direct-sum solvers now evaluate repeated host-side work once per solver
call instead of once per antenna, channel or time step. The 2x2 identity that
starts each antenna's chain is made once. A direction-independent term is
evaluated once per antenna, and again per channel or step only if it says it
depends on them, and antennas whose matrices are bit-equal share one array.
That comparison reads only host bytes: a NumPy value's own, or for the
receptor terms ``C`` and ``H`` the host matrix the value is cast from; a value
on a device is never copied back to the host for it, so a run still makes one
device-to-host transfer, in the result factory.
Within one channel of one step, a product already formed for one antenna is
reused by the next. A beam response is placed on the device once per distinct
response, not once per antenna. The sky-to-horizon transform is done for many
steps in one astropy call. Per-antenna horizontal coordinates, the
troposphere's slant delay and the ionosphere's slant TEC and rotation measure
are computed once per step, not once per channel. Each of these reuses a value
the solver already computed, with the same operands, so no result changes: every
cube below had the same SHA-256 before and after. The 44 documents of the backend
corpus (point, HEALPix and hybrid skies, every optional Jones term, the three
receptor frames) were bit-identical on the Ryzen on NumPy, JAX, Dask
``whole_array`` and Dask with 4096-byte chunks, and on the M1 Max on NumPy, JAX
and Dask ``whole_array`` before the troposphere and ionosphere part was added;
an ``extended`` document, run on the Ryzen only, kept the ten significant bytes
of every ``complex256`` value (its six padding bytes were not initialized then;
a result now stores and hashes them as zero).

AMD Ryzen 9 5900X, 2026-12-23, exclusive Slurm allocation, one core
(``taskset``), CPU frequency governor ``powersave``, one BLAS and XLA thread.
"Before" is commit ``0490b6f2`` (``main`` when the work began) and "after" is
``19d6d15c``. The later commits of the branch (the merges of the job layer, the
shared horizontal-coordinate module and the device-free comparison above)
change no operand and were not timed again. The problems are those of the 2026-12-08 benchmark
run (analytic Airy beam unless named; 16 channels and 10 times, except the
BeamFITS rows and 350 antennas: 4 channels and 2 times). Times are the median of
repeated solves in a fresh process, in seconds; two pairs,
before-after-after-before, and the ratio is after over before for each pair:
below 1 is faster. "+jones" adds G, B, D, X, Kd, a gradient Z and an explicit T.

.. list-table::
   :header-rows: 1

   * - Problem
     - Backend
     - Before
     - After
     - After / before
   * - 7 antennas, 100 sources
     - NumPy
     - 0.149
     - 0.122
     - 0.81, 0.82
   * - 7 antennas, 100 sources, +jones
     - NumPy
     - 0.440
     - 0.373
     - 0.86, 0.84
   * - 7 antennas, 100 sources
     - JAX-CPU
     - 0.940
     - 0.318
     - 0.35, 0.33
   * - 7 antennas, 100 sources
     - Dask ``whole_array``
     - 7.83
     - 3.75
     - 0.48, 0.48
   * - 7 antennas, 1000 sources
     - NumPy
     - 0.789
     - 0.620
     - 0.79, 0.78
   * - 7 antennas, 1000 sources
     - JAX-CPU
     - 2.06
     - 1.37
     - 0.65, 0.68
   * - 7 antennas, 100 000 sources
     - NumPy
     - 70.3
     - 49.4
     - 0.70, 0.70
   * - 37 antennas, 100 sources
     - NumPy
     - 1.72
     - 1.60
     - 0.94, 0.93
   * - 37 antennas, 100 sources
     - JAX-CPU
     - 6.16
     - 3.94
     - 0.64, 0.64
   * - 37 antennas, 1000 sources
     - NumPy
     - 14.5
     - 13.5
     - 0.94, 0.93
   * - 37 antennas, 1000 sources, +jones
     - NumPy
     - 19.7
     - 18.3
     - 0.93, 0.93
   * - 37 antennas, 1000 sources
     - JAX-CPU
     - 27.3
     - 30.6
     - 1.10, 0.93, 1.16, 1.08, 1.10, 1.41 [#c0jax]_
   * - 37 antennas, 1000 sources, polarized, full-efield dipole file
     - NumPy
     - 22.1
     - 21.5
     - 0.98, 0.96
   * - 37 antennas, 1000 sources, polarized, full-efield dipole file
     - JAX-CPU
     - 35.2
     - 24.1
     - 0.67, 0.71
   * - 37 antennas, 1000 sources, four BeamFITS files
     - NumPy
     - 1.23
     - 1.19
     - 0.96, 0.97
   * - 37 antennas, 1000 sources, one BeamFITS file
     - NumPy
     - 0.858
     - 0.810
     - 0.94, 0.95
   * - 127 antennas, 1000 sources
     - NumPy
     - 159
     - 155
     - 0.98, 0.98
   * - 350 antennas, 1000 sources
     - NumPy
     - 59.6
     - 58.9
     - 0.99, 0.99
   * - 19 antennas, HEALPix ``nside: 16``
     - NumPy
     - 8.66
     - 7.92
     - 0.92, 0.91, 0.91, 0.91 [#slowprocess]_
   * - 19 antennas, HEALPix ``nside: 16``
     - JAX-CPU
     - 22.1
     - 13.7
     - 0.61, 0.64
   * - 19 antennas, HEALPix ``nside: 64``
     - NumPy
     - 121
     - 108
     - 0.90, 0.90

.. [#c0jax] Six pairs from two runs; before and after are the medians of their
   six processes. On one core this problem is bimodal under
   JAX before and after the change: single solves of the same process took
   anywhere from 19.5 to 34 s. With every reuse switched off, the changed code
   took 28.5 and 28.6 s (two processes) against 29.9 and 31.5 s with it on, so
   on one core the reuse may cost about 5 % here, inside that spread; switching
   off only the reuse of direction-independent terms made it slower (33.1 and
   33.2 s). On eight cores (``taskset`` 0-7, XLA's own threads), the normal way
   to run JAX, the same problem took 21.3 s before and 18.1 s after, ratios 0.85
   to 0.90 over six pairs, each process within 0.6 s of itself. The reuse is
   kept.

.. [#slowprocess] Four pairs of a second run. In the first run one of the two
   "after" processes took 10.03 s in every solve against 7.93 s in the other, and
   its pair gave 1.14; the second run's eight processes stayed within 0.06 s of
   each other.

The gain is largest where host-side Jones evaluation was largest: small JAX
problems, where it was 71 % of the solve before (in a profile with a block after
each stage) and 17 % after, and few antennas with many sources. On NumPy beyond
a few antennas, 86 to 98 % of the time is the compiled contraction, the phase
exponential and the operand gathers, which this change does not touch, so the
gain there is 1 to 7 %.

JAX on a CPU
~~~~~~~~~~~~

Until row P2 a repeated JAX-CPU solve was slower than a NumPy one on every
problem timed. That had one main cause, a batched ``2x2`` matrix product that
XLA's CPU runtime executes badly, and two smaller ones, which are fixed now. On
the problems of the first GPU run (unpolarized skies without a ``jones:``
block, one polarized one), with four CPU threads against NumPy's one, JAX-CPU
is now faster than NumPy on nine of ten, and still slower on the smallest one.
How far that carries over depends on the problem: see *Where JAX-CPU is still
slower* below.

*Conditions.* AMD Ryzen 9 5900X (``compute04``), governor ``powersave``, JAX
0.10.2 and NumPy 2.3.2 from the locked default environment, 2026-12-24. Each
job had a stated Slurm allocation of four logical CPUs (two cores and their
SMT siblings), not the whole node. Other jobs ran on the node's other CPUs the
whole time (test suites of other lanes; one-minute load average 1.8 to 11 at
the start of a problem), so absolute times carry that noise; before and after
were taken alternately in one job (before, after, after, before for JAX). NumPy
ran on one CPU of the allocation, JAX-CPU with XLA's own threads on all four,
and once more on one CPU. "Before" is ``main`` at ``8e136398``, "after" the
branch with the changes below. Times are medians of five repeated solves in a
fresh process, in seconds, up to the synchronized cube (the strategy's
``solve``, host stages included); "first call" includes compilation. Each value
has a complete benchmark record. 16 channels and 10 times, all correlations
with autocorrelations, analytic beams, ``double``.

.. list-table::
   :header-rows: 1

   * - Problem
     - NumPy, before and after
     - JAX-CPU before
     - JAX-CPU after
     - Before / after
     - After / NumPy
     - After, one CPU
     - JAX first call, before and after
   * - 7 antennas, 100 sources
     - 0.118, 0.116
     - 0.267, 0.264
     - 0.196, 0.193
     - 1.36, 1.37
     - 1.65
     - 0.218
     - 0.935, 0.832
   * - 7 antennas, 1000 sources
     - 0.62, 0.627
     - 0.871, 0.969
     - 0.397, 0.401
     - 2.19, 2.42
     - 0.64
     - 0.802
     - 1.72, 1.09
   * - 37 antennas, 100 sources
     - 1.59, 1.59
     - 2.64, 2.61
     - 0.991, 0.863
     - 2.67, 3.02
     - 0.54
     - 1.5
     - 3.29, 2.22
   * - 37 antennas, 1000 sources
     - 14.3, 14.3
     - 19.1, 20.4
     - 4.62, 4.58
     - 4.12, 4.45
     - 0.32
     - 7.86
     - 19.9, 5.77
   * - 37 antennas, 1000 sources, polarized, dipole
     - 20.5, 20.5
     - 23.1, 23.2
     - 5.2, 5.16
     - 4.44, 4.49
     - 0.25
     - 8.76
     - 24.4, 6.69
   * - 127 antennas, 1000 sources
     - 186, 178
     - 213
     - 66.7
     - 3.19
     - 0.37
     - --
     - 215, 59.5
   * - 37 antennas, 10 000 sources
     - 129, 131
     - 375
     - 54.9
     - 6.82
     - 0.42
     - --
     - 310, 53.4
   * - 19 antennas, HEALPix ``nside: 16``
     - 8.35, 8.4
     - 14.4, 13.6
     - 2.32, 2.33
     - 6.19, 5.83
     - 0.28
     - 3.54
     - 15.2, 3.24
   * - 19 antennas, HEALPix ``nside: 32``
     - 30.2, 30.2
     - 57.1, 57.3
     - 8.76, 8.64
     - 6.52, 6.63
     - 0.29
     - 15
     - 58.6, 11.3
   * - 19 antennas, HEALPix ``nside: 64``
     - 122, 125
     - 221
     - 36
     - 6.14
     - 0.29
     - --
     - 222, 37.2

Every NumPy cube was byte-identical between the two trees; the two NumPy times
of a problem differ only by the noise of the node.
"After / NumPy" below 1 means JAX-CPU is faster. Every JAX result is within the
tolerance (largest difference from NumPy 6.3e-16 of the largest visibility).
The three largest problems (127 antennas, 10 000 sources, ``nside: 64``) had one
pair each and no one-CPU run, because a JAX solve of them before took three and a
half to six minutes; their spread between the fastest and slowest of the five solves
was up to 44 % before (node load 15 to 21) and 24 % after.

The 39 ``double`` documents of the backend corpus (point, HEALPix and hybrid
skies, every optional Jones term, general and single feeds, the three receptor
frames, Gaussian sources, a tracked centre, three solver workers) differ from
NumPy by at most 6.6e-16 of the largest visibility on JAX-CPU after the change
(6.3e-16 before), every element within ``1e-12`` of its own NumPy value.

``pixi run bench`` ran in both trees in one job (before first, then after; not
alternated; four CPUs), 23 tests passed in each. On the 128-tile MWA workload
JAX-CPU took 1.46 s per solve after against 9.41 s before (NumPy 5.43 and
5.22 s). On the two-antenna workloads and the rows for the newer terms JAX-CPU
took 0.59 to 1.07 of its time before and is still 1.02 to 1.90 times the NumPy
time; NumPy itself moved by 0.79 to 1.00 between the two runs, so the smaller
of those changes are within the noise of the node.

*Why JAX-CPU lost, measured per cause.*

- **The batched ``2x2`` product (the main cause).** The contraction formed
  ``J_p C J_q^H`` with ``jnp.matmul``, which XLA lowers to one ``dot_general``
  with the baseline, cell and source axes as batch dimensions and a
  contraction of length 2. The CPU runtime runs such a dot as one tiny matrix
  product per batch element. In a solve of the 37-antenna, 1000-source problem
  with a block after each kernel call, the compiled kernel took 15.3 s of
  21.2 s. The same sums written out elementwise took 1.74 s on the same
  operands (880 calls, timed one by one); at ``jax.lax.Precision.DEFAULT``
  instead of ``HIGHEST`` the dot took 15.6 s, so the precision setting is not
  the cause. On the 7-antenna, 100-source problem: 0.077 s against 0.006 s. The
  optimized program of the old kernel has one ``dot`` and four loop fusions,
  the new one no ``dot`` and nine loop fusions.
- **Zero padding of the source axis.** A compiling backend pads the visible
  sources to a power of two, so that the kernel meets few shapes. That added
  22 % zero sources on the 100-source problems (100 visible, 128 computed),
  2.3 % on the 1000-source ones and 25 % on the HEALPix ones (1536 visible
  pixels computed as 2048), and everything per source -- Jones chain, phase,
  gathers and kernel -- paid for them. With four sizes per octave the HEALPix
  ``nside: 16`` solve took 3.25 s instead of 7.30 s (one sweep, four CPUs, on
  the tree with the first fix).
- **Call size.** With the elementwise kernel, 131072 baseline-cell-source
  triples a call was slower than 65536 (37 antennas, 1000 sources: 7.18 against
  6.04 s; polarized with the dipole beam: 7.68 against 6.42 s; 7 antennas, 100
  sources: 0.245 against 0.223 s; HEALPix ``nside: 16``: 2.77 and 2.79 s; 37
  antennas with 100 sources was fastest at 32768, 0.96 s, against 1.08 s at
  65536 and 1.23 s at 131072). The cubes were byte-identical at every size from
  8192 to 131072.
- **No-op conversions.** A solve called ``asarray`` 505 to 12 380 times on
  arrays already on the device with the asked dtype, each one a device context,
  a ``jnp.asarray`` and a ``jax.device_put`` that returned the same array.
- **Not causes.** Retracing: no steady-state solve of any problem traced the
  kernel or compiled anything (the kernel trace counter and ``jax_log_compiles``,
  both zero); the first solve of a process traces it one to three times. Device
  to host copies: none inside a solve. Host to device transfers: 485 to 7650 per
  solve (2.2 to 97 MB), all host-prepared operands the kernel needs, a small
  share of the time. The time batch: one, two, four and eight steps a call took
  0.269, 0.273, 0.258 and 0.282 s on the 7-antenna, 100-source problem, so the
  cap of four is kept.

*What changed.* On a CPU device the JAX backend reports
:attr:`~radiosim.backends.base.ArrayBackend.elementwise_2x2_contraction`, and
then:

- the compiled kernel writes the ``2x2`` products out entry by entry, in the
  same association, ``(J_p C) J_q^H``, and sums each of the four entries over
  sources on its own (``core/contraction.py``, ``_elementwise_contraction``).
  A test pins the number of ``dot`` operations in the compiled CPU kernel at
  zero. It is not bit-identical to XLA's ``dot``. Over the 44 documents of the
  backend corpus run with JAX-CPU at ``main`` and at this change alone
  (``786c7d6f``), the cubes were byte-identical on the 15 documents whose Jones
  matrices and coherencies are diagonal (unpolarized skies without a ``jones:``
  block), and on the other 29 differed by up to 4.4e-16 of the largest
  visibility with every document at ``double``, and by up to 2.9e-7 with every
  document at ``single`` (float32 round-off; JAX-CPU against NumPy at
  ``single`` was 3.6e-7 before and 4.1e-7 after);
- the source axis is padded to a multiple of an eighth of the next power of
  two, four sizes per octave above 8 sources, instead of to that power of two.
  A drifting sky may meet up to four times as many kernel shapes in a run, each
  compiled once per process; here the first solve of a process took 0.6 to
  2.6 s longer than a repeated one on the seven smaller problems;
- a kernel call aims at 65536 triples instead of 131072;

and ``asarray`` returns an array that is already a strongly typed array of the
asked dtype committed to the backend's device, instead of converting it again;
a test pins zero ``device_put`` calls for it.

NumPy, Dask and a GPU run none of these changes: their kernel keeps ``matmul``
(on a GPU at ``Precision.HIGHEST``, which keeps ``single`` out of TF32), powers
of two and 131072 triples, and ``asarray`` its earlier code path, so their
code path and arithmetic are unchanged. A GPU backend gets a
kernel of its own (``compile_scope`` names the formulation), and the RTX 3090
passed the tests marked ``gpu`` with these changes. JAX-CPU cubes before and after were
byte-identical on six of the ten problems (7 and 37 antennas with 1000
sources, 127 antennas, 10 000 sources, ``nside: 32`` and ``64``) and differed
by 2.9e-16 of the largest visibility on the two 100-source problems, 6.3e-16 on
``nside: 16`` and 3.4e-17 on the polarized one.

*What did not help.* Forming the geometric phase inside the kernel, and taking
the per-baseline rows of the Jones matrices and the envelope there too, so that
no ``(N, F, S)`` phase or gathered copy is made, was slower: 9.40 against 7.01 s
for 37 antennas and 1000 sources, 1.45 against 1.08 s with 100 sources (one run
each, two CPUs, a block after each stage). The phase alone inside the kernel was slower
too, and both changed the output bits. Both were reverted.

*Where JAX-CPU is still slower, and why.* The table above is for unpolarized
skies without a ``jones:`` block (one polarized), and JAX-CPU had four CPU
threads against NumPy's one. Repeated solves of the 7-antenna, 1000-source
problem with other content, and on one thread, after the change (2026-12-25,
same node, allocation and medians, tree at ``064d7c9b``; the
``jones:`` block holds ``G``, ``B``, ``D``, ``X``, ``Rc``, ``Kd``, ``M`` and
``Q``, without ``B`` on one channel, where it would be the identity; the
polarized sky is that of the polarized table problem):

.. list-table::
   :header-rows: 1

   * - 7 antennas, 1000 sources
     - NumPy, one CPU
     - JAX-CPU, four CPUs (two runs)
     - JAX-CPU, one CPU
     - JAX first call, four CPUs
   * - unpolarized
     - 0.709
     - 0.467, 0.436
     - 1.02
     - 1.30
   * - polarized
     - 1.03
     - 0.628, 0.636
     - 1.19
     - 1.74
   * - unpolarized, ``jones:``
     - 1.87
     - 1.70, 1.71
     - 2.46
     - 2.93
   * - polarized, ``jones:``
     - 2.22
     - 1.93, 2.05
     - 2.76
     - 3.51
   * - one channel, one time
     - 0.0113 (first call 0.020)
     - 0.0166, 0.0154
     - 0.0166
     - 0.643
   * - one channel, one time, polarized, ``jones:``
     - 0.0275 (first call 0.036)
     - 0.0364, 0.0346
     - 0.0411
     - 1.73

So at 7 antennas and 1000 sources JAX-CPU was faster only with four threads,
by a margin that shrinks with a ``jones:`` block (0.87 to 0.92 of the NumPy
time here; an independent run on another 7-antenna sky with the same terms
measured 1.21 times the NumPy time with four threads and 1.9 times with one).
On one thread it was slower in every case at 7 antennas and 1000 sources (1.16
to 1.49 times), and one channel of one time step was slower in every case of
the table and paid 0.6 to 1.7 s of compilation on its first call. At 37
antennas, with 1000 sources over 16 channels and 10 time steps, it was faster
in every case timed, also on one thread: polarized, 4.88 to 5.16 s on four CPUs and 8.05 s on
one against NumPy's 21.4 s; polarized with the ``jones:`` block, 19.2 to
23.1 s on four CPUs (four runs, the node busier in the slowest) and 31.7 and
32.0 s on one against NumPy's 49.3 and 50.6 s.

Fewer sources, or one channel of one time step, at 37 antennas (the same
methodology, 2026-12-25, the node busier: load 14 to 17 on 24 threads; the
100-source full-grid row remeasured on a quiet node, below):

.. list-table:: 37 antennas: median of 5 repeated solves, seconds
   :header-rows: 1

   * - Case
     - NumPy, one CPU
     - JAX, four CPUs (two runs)
     - JAX, one CPU
   * - 1000 sources, 16 channels x 10 times
     - 15.4
     - 5.02, 4.80
     - 7.68
   * - 100 sources, 16 x 10 (quiet node, three rounds)
     - 1.650, 1.654, 1.637
     - 0.797, 0.739, 0.765
     - 1.140, 1.181, 1.157
   * - 10 sources, 16 x 10
     - 0.408
     - 0.372, 0.390
     - 0.431
   * - 1000 sources, one channel, one time
     - 0.105
     - 0.062, 0.055
     - 0.148
   * - 100 sources, one channel, one time
     - 0.0201
     - 0.0240, 0.0239
     - 0.0261
   * - 10 sources, one channel, one time
     - 0.0094
     - 0.0194, 0.0207
     - 0.0204

So at 37 antennas JAX-CPU with four threads was faster from 100 sources over
16 channels and 10 time steps, and with 1000 sources for a single channel and
time step; one thread was faster from 100 sources over the full grid (1.4
times with 100). With 10 sources it was level on four threads and slower on one, and one
channel of one time step with 100 or 10 sources took 1.2 to 2.2 times the
NumPy time. An independent run on the same sizes measured the same pattern
(0.125 against 0.072 s on four threads and 0.152 s on one for 1000 sources in
one cell; 0.029 against 0.035 s for 100; 0.391 against 0.398 and 0.423 s for
10 sources over the full grid; 1.74 and 1.76 s against 1.08 and 1.09 s on one
thread for 100 visible sources). Every JAX cube stayed within 5.0e-16 of the
largest NumPy visibility.

The 100-source full-grid row was first measured on the busy node at 1.84 s
for NumPy and 1.90 s for JAX on one thread, with a spread of 1.10 to 2.34 s.
Remeasured on a quiet node (load 3 to 6 on 24 threads), in three rounds that
alternate the three runs, each of 10 repeated solves plus 10 timed
``Simulator.run`` calls, it gave the figures in the table. Each one-thread series of
solves still held one slow solve of 2.0 to 2.2 s, its maximum; the 30
``Simulator.run`` calls took 1.09 to 1.31 s on one thread, 0.69 to 0.83 s on
four and 1.66 to 1.69 s for NumPy, without a second mode.

On the 7-antenna, 100-source problem JAX-CPU takes about 1.7 times the NumPy
time. Its kernel is now a small part of
the solve; the rest is host-side preparation run through JAX one operation at a
time. In a profile with a block after each stage, the per-channel Stokes and
coherency evaluation took 0.062 s of a 0.30 s JAX solve, against about 0.004 s
of NumPy's 0.12 s, because each array operation on host data is a separate JAX
dispatch; the Jones chain, the beam evaluation and the solver loop add 0.12 s
more. The first solve of a process also compiles, 0.64 s more than a repeated one
here. Problems of that size are dominated by host-side work that the backend
does not change.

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

Two runs with the channel axis inside the kernel (2026-12-13, Apple M1 Max, 10
cores, 64 GB, other jobs running, load average about 3; 5 steady iterations
each), next to two of the commit before it, taken in alternation:

- NumPy: medians 4.68 and 4.69 s per call, against 4.79 and 4.86 s before;
  ``tracemalloc`` peak 51 MB against 197 MB. ``max|V| = 16.4``, and the cubes
  are byte-identical.
- JAX-CPU: 13.7 s for the first call in both runs, compilation included, against
  42.5 and 42.6 s before; then medians of 11.4 and 11.7 s per call against 15.9
  and 16.0 s, 2.4 to 2.5 times the NumPy time.
  ``max|dV| = 5.3e-12`` against NumPy, inside the ``atol = 1.64e-11`` the
  relative rule gives at this ``max|V|``. Its ``tracemalloc`` peak (3.7 MB) does
  not count XLA's own buffers.

**Dask is not timed on this workload, and that is a stated limit.** One solve of
the same array with 100 sources drawn the same way (another seed), 16 channels
and 6 times (one ``calculate_visibility`` call per backend, timed to the
synchronized host copy; ``whole_array`` chunks; the same M1 Max with other jobs
running, load average falling from about 230 to 5) took 7351 s and 14.4 GB of
peak RSS. NumPy took 29.9 s and 0.84 GB, JAX-CPU 60.8 s (compilation included)
and 1.4 GB. All three gave ``max|V| = 20.04``. A Dask record needs seven such
calls. The Dask rows of the smaller workloads stay in every run and are
byte-identical to NumPy.

Rows for the newer terms
~~~~~~~~~~~~~~~~~~~~~~~~

``tests/performance/test_newer_term_benchmarks.py`` adds 13 rows: a run with no
optional term, the gain draws and fluctuation processes, a gain table, a
turbulent ionosphere with frozen-flow drift, an IONEX ionosphere, general,
single and tabulated feeds and the tracked phase centre on a point sky of 1024
sources drawn on the whole sphere, and the first, the draws, the screen and the
tracked centre on a HEALPix ``nside: 8`` map. It times the strategy's
``solve(Simulator.build_solve_request())``: everything the solver does per run,
host-side Jones evaluation included, without sky loading and result assembly.
The array is the test fixture's two antennas (three baselines), three channels
and two integrations, so these rows show what each term adds where host-side
work dominates, not how a large problem scales. Its document is written beside
the main one, with ``-newer-terms`` before the extension.

One run (2026-12-17, Apple M1 Max, other jobs running, load average 7.5 to 9.7;
at least five steady iterations each): **JAX-CPU was slower than NumPy on every
row, 1.5 to 2.1 times the NumPy median**, and Dask 3.7 to 9.9 times. NumPy took
0.018 to 0.026 s per solve for every row except the turbulent screen (0.064 s on
the point sky, 0.047 s on HEALPix). The screen is evaluated on the host in NumPy
under both backends, but it still added more time under JAX than under NumPy:
1.41 times as much on the point sky and 1.24 times on HEALPix (medians of 41
interleaved rounds in a review rerun). That is less than the factor of about 1.9
by which the rest of the solve grows, so JAX's ratio is lowest on these two rows
(1.6 and 1.5). The kernel is
compiled once per shape and shared by every call in the process, so only the
first row of each sky paid for a compilation (1.35 s point, 0.72 s HEALPix).
The JAX rows differed from NumPy by at most 4.5e-16 of each row's largest
visibility, and Dask was byte-identical.

Reproducing the records
-----------------------

.. code-block:: bash

   pixi run bench
   pixi run -e gpu bench-gpu  # Linux with an NVIDIA GPU; fails without one

On a machine with more than one GPU, ``bench-gpu`` needs
``RADIOSIM_BENCH_GPU_INDEX`` set to the JAX id of the GPU to measure; with one
GPU it uses that one.

The performance tests are marked ``performance`` and ``slow``, so
``pixi run test`` filtered by ``-m "not slow"`` and CI both exclude them; they
never gate. They assert record completeness and correctness against NumPy --
never a time threshold, because a timing assertion on shared hardware is a
flake generator rather than a guarantee.

Each run writes ``output/benchmarks/<UTC timestamp>-<host tag>.json``, which is
gitignored. Every record states the hardware, the accelerator (or its absence),
the backend and its version, the full precision tree, the antenna, baseline,
source, pixel, time and frequency counts, setup versus steady-state timing,
first-call excess, how often the kernel was traced for the compiler in the first
call and in the steady-state calls, host-transfer time, peak host memory, and the
correctness tolerance against NumPy. A record missing any of these is a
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

``extended`` gives no more accurate visibilities than ``double`` while the
``float64`` phase dominates the error, which it does at these baselines.
Measured on x86-64 (80-bit ``long double``; 6 antennas to 2724 m, 50 sources,
3 instants, 150 and 250 MHz, a 14 m uniform-aperture analytic beam), as
``max|V - V_exact| / max|V_exact|`` against a 50-digit mpmath direct sum:
``6.25e-14`` unpolarized and ``6.46e-14`` polarized under both presets. With
RadioSim's own phasor taken as exact, which isolates the coherency, the Jones
products and the source sum, ``double`` is ``3.13e-16`` and ``3.01e-16`` and
``extended`` ``1.36e-19`` unpolarized; the polarized ``3.03e-17`` measured
there came from a ``float64`` coherency that has since been widened, and a
separate 40-source polarized sum reached ``1.72e-19`` with that cast removed.
The preset therefore pays off only where the phase error is not the largest
term.

Sky operations on ``float128`` columns compute at ``float128`` and round a
value only where its storage dtype is narrower, as the ``float64`` HEALPix
maps of this preset are. That covers points binned into a HEALPix map and
combined with one (Stokes I and V; Q and U take the basis rotation below),
piecewise spectra and polarization tables evaluated for a map or for the
direct solver, maps converted to point sources and back, a Rayleigh-Jeans map
given in ``Jy/sr`` and converted to kelvin at construction, concatenated
polarization tables, ``nearest`` and ``loglog`` frequency resampling, Q/U and
Planck-intensity regridding, bright-source subtraction's map buffers and
catalogue fluxes, and the coherency, in each case apart from the ``float64``
functions listed below.

The scalar prefactors applied to those values are formed at the values' width
too: the two Rayleigh-Jeans factors (kelvin per jansky and jansky per kelvin)
and the two Planck prefactors (``2 h nu^3 Omega / c^2`` and ``h nu / k``) are
computed exactly from the SI values of ``h``, ``k_B`` and ``c`` and rounded
once to ``float128``; the ratio of a channel frequency to a reference or break
frequency in power-law, log-polynomial, ordinary-polynomial and piecewise
spectra is divided at ``float128`` (the ``float64`` frequencies convert
exactly); and ``loglog`` resampling takes the logarithms of the frequencies at
``float128``. Against a 60-digit evaluation on x86-64 the largest relative
errors fell from ``1.09e-16`` to ``5.3e-20`` for the Rayleigh-Jeans factors
(2001 frequencies from 50 MHz to 1.4 GHz), from ``1.46e-16`` to ``1.5e-19``
for a Planck conversion at 150 MHz and 300 K and from ``1.74e-15`` to
``3.1e-19`` at 857 GHz and 2.725 K, from ``8.4e-17`` to ``8.7e-20`` for a
power law or piecewise spectrum of index -0.8 between 101 and 199 MHz from
97 MHz, and from about ``2e-15`` to ``1.3e-18`` for ``loglog`` resampling of
an index -0.8 spectrum over sample spacings from 0.1 per cent to a factor of
two. Values of ``float64`` or narrower keep ``float64`` prefactors, so
``single``, ``mixed`` and ``double`` are unchanged bit for bit, as is
``extended`` wherever ``long double`` is ``float64`` (arm64 macOS).

Powers need one more step on Intel macOS. NumPy's macOS builds do not call the
C library's ``powl``: they round a ``long double`` base and exponent to
``float64`` and call ``pow`` (``NPY_BLOCK_POWL``; NumPy issues 8307 and 8608),
so a spectrum formed with NumPy's ``**`` keeps only ``float64`` accuracy there.
RadioSim forms its real powers with ``radiosim.core.precision.real_power``,
which measures NumPy's ``long double`` power once per process. Where it keeps
its width (Linux x86-64), the operator is used and results are unchanged.
Where it does not, the power is evaluated at the working width in basic
arithmetic: one whole exponent up to 64 in size by squaring, 0.5 by the square
root, both within one rounding (``5.5e-20``), and any other exponent, or a base
of extreme size, by logarithm and exponential. For the latter, and results between ``e^-20`` and
``e^20``, the largest relative error found against a 300-bit evaluation is
``5.6e-20``. That is a measurement, not a proven bound: 11 million operands on
x86-64 Linux, random ones, ones at the steps of the evaluation and the ranges
the spectra and analytic beams produce, each refined by a search for a larger
error. For larger or smaller results the error grows roughly in proportion to
the size of the result's logarithm.

This evaluation is slower than NumPy's ``power``, which on macOS is a ``float64`` one. For a
million values under Rosetta 2 on an M1 Max, an exponent such as -0.8 took 24 s
against 0.16 s (about 150 times), a cube about 30 times and a 32nd power about
70 times as long; a square took half the time and a square root twice. The same
code on native x86-64 Linux, where RadioSim does not use it, took 1 s for an
exponent such as -0.8, about 3 times NumPy's full-width power there. Intel Mac
hardware has not been measured.

These are the steps known to still work in ``float64``; the list comes from
reading and measuring the code, not from a proof that there is no other:

- bright-source subtraction's Gaussian fits (SciPy), its candidate detection
  and ranking (a ``float128`` map is searched as read at ``float64``, so
  ripples below ``float64`` resolution are not candidates), and its inpainting
  fills (only the filled pixels are written back);
- ``cubic`` frequency resampling (SciPy's spline solve refuses ``float128``);
- the frame conversion of a HEALPix map, through healpy's harmonic rotation
  and interpolation;
- the cosine and sine of a polarization rotation whose angle is ``float64``:
  Faraday rotation by an ordinary rotation measure (no table), and the turn
  of Q and U into a pixel's or another tangent basis, which points binned
  into a HEALPix map take. The products are formed at ``float128``, but the
  rounded cosine and sine leave Q and U up to about ``7e-17`` of the polarized
  amplitude from the exact rotation of the same angle (20 000 random angles,
  x86-64), and more relative to a Q or U that nearly cancels. At ``float128``
  throughout the same rotations are typically about ``1e-20`` of the
  amplitude;
- the HEALPix direct-sum solver's read of a map, cast to ``float64`` on the
  host before its brightness factor is applied (a ``float128`` map, which
  only a ``healpix_maps: float128`` override gives, is read at ``float64``
  there; the factor itself is ``float128``), and the conversions between
  Rayleigh-Jeans and Planck temperatures of a SkyH5 file's maps
  (``temperature_laws``), which work on ``float64`` file data;
- source positions, frequencies, the rotation angle an intrinsic
  polarization table is turned by, and the direct solver's phase path, which
  are ``float64`` under every preset.

A precision override replaces the complete precision tree; it is not deeply
merged with the document. Presets and custom leaves are mutually exclusive in
one value. Explicit JAX/Dask plus ``float128`` is rejected during configuration
resolution, before importing the optional backend.

Installation
------------

NumPy ships with the base installation. The Pixi environment of the
repository (``pixi install``, see :doc:`../installation`) also provides JAX
and Dask. RadioSim's distribution is ``pyradiosim`` and is not on PyPI yet;
``pip install radiosim`` installs a different project of the same name.

The standard pixi gates declare a **CPU-only** ``jax``/``jaxlib`` so the
NumPy/JAX parity tests actually run rather than being skipped. The
isolated Linux ``gpu`` environment carries the CUDA 13 JAX stack and has a
strict preflight; it is the environment in which one NVIDIA RTX 3090 was measured
(`First GPU run`_), and it gates nothing. The device-named PyPI extras ``gpu``,
``gpu-cuda``, ``gpu-rocm`` and ``tpu`` were removed before ``0.3.0``, when
RadioSim had measured no accelerator, so an installable extra named for one
advertised a capability nothing had shown; one GPU measured since does not make
a vendor build RadioSim's to ship, so they stay removed. A user with their own
accelerator hardware installs the vendor's JAX wheel directly and names the
device in ``execution.jax.device``.
