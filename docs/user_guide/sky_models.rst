Sky Models
==========

RadioSim supports multiple sky models for visibility simulations.

Gaussian source morphology
--------------------------

Point components may carry ``major_arcsec`` and ``minor_arcsec`` FWHMs and a
``pa_deg`` major-axis position angle measured east of catalogue north. The
direct RIME solver pushes the catalogue East/North angular tangents through
the pressure-zero ICRS-to-AltAz transform independently per source and time.
The full ENU baseline, including its vertical component, is projected onto
those tangents before the Gaussian Fourier envelope is evaluated. Applying
the catalogue ellipse covariance in this basis transports its position angle
and retains the transform's local angular scale, including aberration.

This is a local small-source approximation with the Jones response evaluated
at the component centre. It does not integrate sky curvature or Jones variation
across a large extended component. Independent public-path regressions compare
the envelope amplitude with converged resolved-brightness quadrature for narrow
circular and elliptical sources. Zero-size components follow the point-source
path, and zero baselines retain the component's integrated flux.

This morphology is supported by ``rime``; ``mmode`` rejects Gaussian components.

Available Sky Models
--------------------

GLEAM Catalog
^^^^^^^^^^^^^

The GaLactic and Extragalactic All-sky MWA (GLEAM) catalog provides
point source positions and fluxes.

.. code-block:: python

   from radiosim.core.precision import PrecisionConfig
   from radiosim.core.sky.loaders import load_gleam

   precision = PrecisionConfig.standard()
   sky = load_gleam(flux_limit=1.0, max_rows=10000, precision=precision)

Configuration:

.. code-block:: yaml

   sky_model:
     flux_unit: "Jy"
     sources:
       - kind: gleam
         flux_limit: 1.0
         max_rows: 10000
         catalog: gleam_egc

Global Sky Model (GSM)
^^^^^^^^^^^^^^^^^^^^^^

The Global Sky Model provides diffuse emission.

.. code-block:: python

   import numpy as np
   from radiosim.core.precision import PrecisionConfig
   from radiosim.core.sky.loaders import load_diffuse_sky

   precision = PrecisionConfig.standard()
   frequencies = np.linspace(100e6, 200e6, 11)  # Hz
   sky = load_diffuse_sky(
       model="gsm2008",
       frequencies=frequencies,
       nside=64,
       precision=precision,
   )

Configuration:

.. code-block:: yaml

   sky_model:
     flux_unit: "Jy"
     sources:
       - kind: gsm2008
         nside: 64

Every diffuse model -- ``gsm2008``, ``gsm2016``, ``lfsm``, ``haslam`` and
``pysm3`` -- delivers Rayleigh-Jeans (antenna) temperature, so
``load_diffuse_sky`` and ``load_pysm3`` default to
``brightness_conversion="rayleigh-jeans"``. ``"planck"`` would read the same
kelvins as Planck brightness temperatures and lower the flux density by
``x / (e^x - 1)`` with ``x = h nu / k T``. Over the whole CMB-free sky that
is negligible at 100-150 MHz (at most 0.001%), about 0.03% at 408 MHz,
0.4-0.8% at 1 GHz and 1-3% at 1.4 GHz, but individual cold pixels can lose
most of their flux at GHz frequencies.

In a YAML configuration ``sky_model.brightness_conversion`` (default
``planck``) is the target every source is combined and simulated under, so a
configuration whose sky contains a diffuse model should set it explicitly:

.. code-block:: yaml

   sky_model:
     brightness_conversion: rayleigh-jeans
     sources:
       - kind: gsm2008
         nside: 64

Alias forms resolve through the loader registry. For example,
``kind: gsm2008`` becomes ``diffuse_sky`` with ``model: gsm2008``,
and explicit fields still win:

.. code-block:: yaml

   sky_model:
     sources:
       - kind: gsm2016
         options:
           nside: 128
       - kind: gsm2016
         options:
           model: haslam
           nside: 64

Combined Models
^^^^^^^^^^^^^^^

Combine diffuse and point source emission:

.. code-block:: python

   from radiosim.core.sky import prepare_sky_model
   from radiosim.core.sky.loaders import load_diffuse_sky, load_gleam
   from radiosim.core.precision import PrecisionConfig
   import numpy as np

   precision = PrecisionConfig.standard()
   frequencies = np.linspace(100e6, 200e6, 11)

   gleam = load_gleam(flux_limit=1.0, max_rows=10000, precision=precision)
   gsm = load_diffuse_sky(
       model="gsm2008",
       frequencies=frequencies,
       nside=64,
       precision=precision,
   )
   combined = prepare_sky_model(
       [gleam, gsm],
       representation="healpix_map",
       nside=64,
       frequencies=frequencies,
       mixed_model_policy="warn",
       brightness_conversion="rayleigh-jeans",
       precision=precision,
   )

The point catalog and the diffuse model carry different
``brightness_conversion`` labels (``planck`` and ``rayleigh-jeans``), so
``prepare_sky_model`` needs the explicit target; without one it raises rather
than pick a convention silently.

Mixing point catalogs with diffuse HEALPix models is blocked by default
because it can double-count bright sources. If disjointness was verified
out of band, pass ``assume_disjoint=True`` (or ``sky_model.assume_disjoint:
true`` in YAML) to skip only the double-counting rules while keeping
monopole checks. Set ``mixed_model_policy="warn"`` or ``"allow"`` only
when you need the broader override that also relaxes UNKNOWN monopole
escalation.

Test Sources
^^^^^^^^^^^^

Simple point sources for testing:

.. code-block:: python

   from radiosim.core.sky import create_test_sources
   from radiosim.core.precision import PrecisionConfig

   precision = PrecisionConfig.standard()
   sky = create_test_sources(
       num_sources=100,
       flux_range=(2.0, 8.0),
       dec_deg=-30.0,
       spectral_index=-0.8,
       precision=precision,
   )

Configuration:

.. code-block:: yaml

   sky_model:
     flux_unit: "Jy"
     sources:
       - kind: test_sources
         num_sources: 100

Extragalactic Point Sources (Mittal et al. 2024)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A statistical extragalactic foreground population following Mittal,
Kulkarni, Anstey & de Lera Acedo 2024 (MNRAS 534, 1317; the model behind
the ``epspy`` package — cite that paper when you use this loader): source
counts drawn from a validated ``dN/dS`` preset (Gervasi et al. 2008 by
default; Mandal et al. 2021 and Intema et al. 2017 also ship), unclipped
Gaussian spectral indices (default ``(-0.681, 0.5)``, the paper's
``beta ~ N(2.681, 0.5)`` in RadioSim's ``S ∝ nu^alpha`` convention via
``alpha = 2 - beta``), and by default angular clustering from the paper's
power-law 2PACF (Rana & Bagla 2019: ``A=7.8e-3``, ``gamma=0.821``; pass
``clustering_amp=0`` for an isotropic sky):

.. code-block:: python

   import numpy as np
   from radiosim.core.sky import load_extragalactic_point_sources
   from radiosim.core.precision import PrecisionConfig

   precision = PrecisionConfig.standard()

   # Discrete sources for the point-source RIME (exact positions).
   sky = load_extragalactic_point_sources(
       flux_range_jy=(1e-2, 1e-1),
       seed=42,
       precision=precision,
   )

   # Deep populations stream directly into HEALPix brightness maps in
   # bounded memory (no per-source arrays, no max_sources ceiling).
   maps = load_extragalactic_point_sources(
       flux_range_jy=(1e-6, 1e-1),
       representation="healpix_map",
       nside=128,
       frequencies=1e6 * np.arange(50, 201),
       seed=42,
       precision=precision,
   )

Configuration (aliases ``eps`` and ``mittal2024`` also work):

.. code-block:: yaml

   sky_model:
     flux_unit: "Jy"
     sources:
       - kind: extragalactic_point_sources
         options:
           flux_range_jy: [0.01, 0.1]
           clustering_amp: 0.0078
           seed: 42

The realization is reproducible from the seed recorded in the model's
provenance. Note one deliberate difference from the ``epspy`` reference
implementation: fluxes are sampled from the stated ``dN/dS`` with the
correct integration measure, whereas ``epspy``'s log-grid draw omits the
``dS`` cell widths and therefore realizes a fainter ``dN/dS · S⁻¹``
distribution (its documented ~1.3 K mean sky temperature at 150 MHz for
the deep fiducial range corresponds to ~17 K under the stated counts).
Expect this loader to produce the brighter, count-consistent sky; see
``radiosim/core/sky/loaders/extragalactic.py`` for the full deviation
list.

Custom Point Sources
--------------------

Define custom point sources programmatically using ``create_from_arrays()``:

.. code-block:: python

   import numpy as np
   from radiosim.core.sky import create_from_arrays
   from radiosim.core.precision import PrecisionConfig

   precision = PrecisionConfig.standard()
   sky = create_from_arrays(
       ra_rad=np.deg2rad([0.0, 15.0]),
       dec_rad=np.deg2rad([-30.0, -30.0]),
       flux=np.array([10.0, 5.0]),
       spectral_index=np.array([-0.7, -0.8]),
       precision=precision,
   )

RadioSim keeps custom catalogs in columnar arrays rather than per-source
dictionaries, so ``create_from_arrays()`` is the direct construction API.

Polarized Sources
^^^^^^^^^^^^^^^^^

Include polarization (Stokes I, Q, U, V):

.. code-block:: python

   sky = create_from_arrays(
       ra_rad=np.deg2rad([0.0]),
       dec_rad=np.deg2rad([-30.0]),
       flux=np.array([10.0]),
       spectral_index=np.array([-0.7]),
       stokes_q=np.array([1.0]),
       stokes_u=np.array([0.5]),
       stokes_v=np.array([0.0]),
       precision=precision,
   )

A source's ``rotation_measure`` is its **intrinsic**, source-frame Faraday
rotation and is applied here, to the source's own ``(Q, U)``; the *ionospheric*
rotation measure along the line of sight belongs to the ``jones.Z`` term
(:doc:`jones_terms`), is configured separately, and composes with this one
rather than duplicating it.

Declaring the tangent-polarization frame
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``stokes_q`` and ``stokes_u`` are not self-describing numbers. They are the
components of a linear-polarization tensor in a **tangent basis at each
direction**, and two catalogs that disagree about that basis disagree about the
sky while carrying identical columns. RadioSim therefore stores the convention
explicitly, in the frozen ``TangentPolarizationFrame`` record:

.. code-block:: python

   from radiosim.core.sky.containers import TangentPolarizationFrame

   frame = TangentPolarizationFrame.canonical("icrs")
   tuple(frame.as_mapping())
   # ('schema_version', 'coordinate_frame', 'axes', 'position_angle',
   #  'linear_complex', 'stokes_v')

The six keys are exhaustive and each carries a fixed meaning:

``schema_version``
   The literal ``radiosim.sky-tangent-polarization.v1``.
``coordinate_frame``
   ``icrs`` or ``galactic`` -- the frame whose pole defines the tangent basis.
``axes``
   ``north_east``: the basis is (North, East) at each direction, pole-transported
   from that frame's own pole.
``position_angle``
   ``north_through_east``, the IAU sense, for anything RadioSim stores.
``linear_complex``
   ``q_plus_i_u``: the linear pair is combined as ``Q + iU``.
``stokes_v``
   ``iau_incoming_r_minus_l``.

Point ``Q``/``U`` are defined in the local tangent plane of each catalog
direction and HEALPix ``Q``/``U`` in the local tangent plane of each pixel. A
payload with non-zero ``Q`` or ``U`` must carry the frame; an ``I``/``V``-only
payload may omit it, because ``V`` is a scalar with no tangent-basis dependence.
Constructing a polarized payload without one is rejected rather than defaulted.

A **source** may use the HEALPix/CMB sense, in which the position angle runs
North through *West*. That reverses the sign of ``U`` alone. Declare the source
convention and let RadioSim convert it; the stored frame is always canonical:

.. code-block:: python

   stokes_q, stokes_u = TangentPolarizationFrame.to_canonical(
       stokes_q=stokes_q,
       stokes_u=stokes_u,
       position_angle="north_through_west",
   )

Relabelling a Galactic polarized map ``icrs``, rotating only pixel indices, or
copying ``Q``/``U`` through a coordinate conversion without the accompanying
spin-2 rotation are all different sky objects, not shortcuts.

In a YAML document the block sits on a sky source, with the same six keys:

.. code-block:: yaml

   sky_model:
     sources:
       - kind: test_sources
         polarization_fraction: 0.12
         stokes_v_fraction: 0.03
         tangent_polarization_frame:
           schema_version: radiosim.sky-tangent-polarization.v1
           coordinate_frame: icrs
           axes: north_east
           position_angle: north_through_east
           linear_complex: q_plus_i_u
           stokes_v: iau_incoming_r_minus_l

A source that declares linear polarization without the block is rejected during
config validation with the ``mmode_polarization_frame`` issue code, before any
backend allocation or output path is created. ``position_angle`` is the one key
whose document value may differ from the stored one: a document may declare
``north_through_west`` to describe its own source, and the conversion above is
applied before storage.

The declaration describes what the source's **loader returns**. ``Simulator``
setup applies it to that output, after the loader runs and before sources are
combined or either solver (``rime`` or ``mmode``) reads the sky:

- ``position_angle: north_through_west`` negates ``U`` -- the point-source
  ``stokes_u`` column, its per-channel ``spectrum.stokes_u`` when present, and a
  HEALPix ``u_maps`` cube alike. ``I``, ``Q``, ``V`` and any rotation measure (a
  physical quantity, independent of the angle convention) are unchanged. The
  visibilities, and therefore ``scientific_sha256``, change accordingly; the
  resolved configuration in the result's provenance records the declaration
  exactly as written.
- ``coordinate_frame`` must name the frame the payload's ``Q``/``U`` are
  actually written in. Point-source ``Q``/``U`` are always in the ICRS tangent
  basis of their RA/Dec, so a point source admits only ``icrs``; a HEALPix map
  admits only its own frame. Any other value raises ``ValueError`` naming the
  source: RadioSim does not rotate a tangent basis here, and relabelling one
  would describe a different sky.
- A linearly polarized HEALPix payload then carries the canonical frame,
  attached through the container's stored-native identity
  (``HealpixData.tangent_polarization_frame`` and
  ``polarization_materialization``). Combining an attached payload with other
  sources is refused by ``prepare_sky_model`` until combination can carry that
  evidence, so a declared polarized HEALPix source must be the only sky
  source.
- A loader that already returns the canonical frame admits only the matching
  canonical declaration. ``pysm3`` with ``include_polarization: true`` is such a
  loader: PySM3 writes the HEALPix/COSMO convention, and the loader converts it
  to IAU and attaches the canonical ICRS frame itself, so declaring
  ``north_through_west`` on it -- which would flip ``U`` a second time -- is
  rejected.

A source without a ``tangent_polarization_frame`` block is read as canonical
IAU ``icrs`` (point) or canonical in the map's own frame (HEALPix), exactly as
before; only the polarized ``mmode`` gate requires the block.

HEALPix Sky Maps
----------------

Convert point sources to multi-frequency HEALPix maps:

.. code-block:: python

   import numpy as np
   from radiosim.core.sky import materialize_healpix_model

   frequencies = np.linspace(100e6, 200e6, 11)
   sky_healpix = materialize_healpix_model(
       sky,
       nside=64,
       frequencies=frequencies,
   )

Convert a HEALPix-only model back to a point-source view explicitly:

.. code-block:: python

   from radiosim.core.sky import materialize_point_sources_model

   point_view = materialize_point_sources_model(
       sky_healpix,
       frequency=100e6,
       lossy=True,
   )

Lossy HEALPix-to-point conversion is never implicit. Simulator configs
must opt in with ``visibility.allow_lossy_point_materialization: true``
before requesting ``visibility.sky_representation: point_sources`` for a
HEALPix-only model.

Public Sky API
--------------

The root ``radiosim.core.sky`` package is intentionally small. The stable
entry points are:

- constructors: ``create_empty()``, ``create_from_arrays()``, ``create_test_sources()``
- transforms: ``prepare_sky_model()``, ``materialize_healpix_model()``,
  ``materialize_point_sources_model()``, ``with_memmap_backing()``
- IO: ``load_skyh5()``, ``save_skyh5()``, ``to_pyradiosky()``, ``write_bbs()``
- discovery: ``estimate_healpix_memory()``, ``list_all_models()``,
  ``get_catalog_info()``

Lower-level implementation helpers remain in their defining modules and
are not part of the root public contract.

Flux Limits
-----------

Control simulation speed with flux limits:

.. code-block:: python

   # Only sources brighter than 1 Jy
   sky = load_gleam(flux_limit=1.0, max_rows=10000, precision=precision)

   # Include fainter sources (slower)
   sky = load_gleam(flux_limit=0.1, max_rows=10000, precision=precision)

Spectral Index
--------------

Source fluxes are scaled with frequency using spectral index:

.. math::

   S(\nu) = S_0 \left(\frac{\nu}{\nu_0}\right)^{\alpha}

where :math:`\alpha` is the spectral index (typically -0.7 to -0.8) and
:math:`\nu_0` is the catalog reference frequency (stored per model).

Sky Model Selection Guide
-------------------------

.. list-table::
   :header-rows: 1

   * - Use Case
     - Recommended Model
   * - Quick testing
     - ``create_test_sources()``
   * - Point source calibration
     - ``load_gleam()``
   * - Diffuse emission
     - ``load_diffuse_sky(model="gsm2008")``
   * - Full sky simulation
     - ``prepare_sky_model([gleam, gsm])``
   * - Custom science
     - ``create_from_arrays()``

Parallel Sky Loading
--------------------

``execution.sky_loading`` controls how the sources in ``sky_model.sources``
are loaded concurrently. ``executor: auto`` (the default) uses a thread pool
for catalog queries, and a process pool for diffuse, synthetic and file
loaders only when that is safe. Every process pool uses the ``spawn`` start
method on every platform, and a spawned worker re-executes the script that
started the run before it loads anything. Whether that script guards its
top-level code cannot be checked, so whenever a worker would re-execute a
user script (or a ``python -m`` module) ``auto`` uses threads instead and
records the reason. The run's history carries the requested and the actual
executor as a ``RADIOSIM_SKY_LOADER_JSON=`` line, so guard-less scripts such
as:

.. code-block:: python

   from radiosim.api.simulator import Simulator

   sim = Simulator.from_yaml("config.yaml")
   sim.run()

work unchanged. On measured diffuse workloads threads were as fast as
processes (pygdsm, healpy and NumPy release the GIL for most of the work, and
a process pool pays worker start-up plus pickling every finished map back to
the parent).

``executor: process`` is always honoured when requested explicitly, so a
script that sets it must keep its top-level code under a main guard:

.. code-block:: python

   from radiosim.api.simulator import Simulator

   if __name__ == "__main__":
       sim = Simulator.from_yaml("config_with_process_executor.yaml")
       sim.run()

Without the guard every worker starts the simulation again and the load fails
with ``SkyLoadAggregateError``. The ``radiosim`` command line is guarded, so
``executor: process`` works there.

Performance Considerations
--------------------------

- **Number of sources**: More sources = longer runtime
- **HEALPix resolution**: Higher nside = more pixels = slower
- **Flux limit**: Higher limit = fewer sources = faster

Backend selection is resolved consistently, but it does not establish
end-to-end GPU acceleration for either high-level sky representation. Benchmark
point-source and HEALPix workloads separately, report the actual backend and
device, and compare numerical results with NumPy before making a performance
claim.
