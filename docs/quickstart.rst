Quick Start Guide
=================

Validate and run the shipped offline example:

.. code-block:: bash

   pixi run radiosim validate configs/config.yaml
   pixi run radiosim --config configs/config.yaml

``radiosim validate`` resolves schema, semantics, source paths, backend policy,
precision, and frequency samples, and then runs the setup checks that need no
data: it resolves the instrument from its local layout file, the baseline
selection, the receptors, the Jones inventory (so a ``jones:`` block that is
exactly the identity is rejected), the beam assignments and the beam plans
(``beams.squint`` feasibility at every channel and its feed label against the
receptor basis), applies the m-mode public-scope rules the document decides,
and checks the workflow output settings. Each check runs whenever its inputs
resolved, so independent rejections are reported together; a check that
needs a step that failed is listed as not checked. It exits 1 on any
rejection. It loads no sky, reads no beam data (path resolution only opens
each named input file to confirm it is readable), builds no beam evaluator,
allocates no backend, touches no network, creates no output, and opens no
browser, so it ends by listing what it did not check: each sky source, the
beam evaluators (analytic set-up, the beam precision this platform supports,
FITS contents), the backend, and for m-mode the spectrum and source-shape
checks and truncation gate. "Valid as a document" therefore means the listed checks passed, not that
the run is guaranteed to succeed.

An instrument source that is a whole dataset (``uvfits``,
``measurement_set``), or a ``known_telescope`` with ``registry_policy:
allow_network``, is not resolved by ``validate``. Nothing that needs the
antennas is then checked: baseline selection, receptors, the Jones inventory
(so ``jones: {G: {}}`` validates and the run rejects it), beam assignments and
plans, the m-mode Jones and beams rules, and the antenna limits of a UVFITS
result. The output lists each of them under "Not checked because setup reads
the instrument source".

The time ``validate`` takes grows with the number of candidate baselines, which
is ``N (N + 1) / 2`` for ``N`` antennas whatever ``baseline_selection`` keeps:
it builds all of them. A few antennas take about two seconds, nearly all of it
start-up; 2000 antennas (2,001,000 baselines) took 58 seconds on an Apple M1
Max, and several times that on the same machine under load.

Start from a template
---------------------

.. code-block:: bash

   radiosim init --output starter.yaml
   radiosim validate starter.yaml
   radiosim --config starter.yaml

``radiosim init`` writes the template and, next to it, the five-antenna
HERA-like ``antenna_layout.txt`` it names, so the template is valid wherever it
is created (an installed package does not ship the repository's
``antenna_layout_examples/``). Unedited it simulates ten synthetic
``test_sources`` with a flat spectrum (no download), two 60 s integrations in
three 1 MHz channels at 100-102 MHz, with the ``rime`` solver on NumPy and
``offline: true``, and writes ``output/starter/visibilities.h5`` beside the
template; later runs take the next free ``starter-NNN`` directory. Relative
paths in the template resolve against its own directory.

YAML construction
-----------------

.. code-block:: python

   from radiosim import Simulator

   simulator = Simulator.from_yaml("configs/config.yaml")
   result = simulator.run(progress=False)
   print(f"Result shape: {result.visibilities.shape}")
   print(f"Stokes-I shape: {result.stokes_i().shape}")
   assert result is simulator.result

``from_yaml`` resolves scientific configuration but never executes CLI
``workflow`` actions.

The canonical result also exposes ``flags``, ``weights``, ``time_grid``,
``frequencies_hz``, ``channel_widths_hz``, ``correlations``,
``scientific_sha256``, and ``provenance_sha256``. Save an exact final artifact
through the typed API:

.. code-block:: python

   from radiosim import ResultFormat

   hdf5_path = simulator.save(
       "output/example",
       format=ResultFormat.HDF5,
   )

HDF5 is complete and reconstructable. ``SUMMARY_JSON`` is bounded metadata
only; ``MS`` and ``UVFITS`` are explicit standard-format projections. Python
and direct ``simulate`` calls never prompt or apply CLI suffix policy.

Call ``simulator.check_result_format(ResultFormat.UVFITS)`` before ``run()`` to
learn whether the format can hold the run; it resolves the instrument and
computes nothing.  A Measurement Set or UVFITS export always states
``export_pol_convention``: ``sum`` keeps ``XX + YY = I``, and ``avg`` stores
every correlation times 2 so that ``I = (XX + YY) / 2``, as CASA forms it.
Linear feeds also state ``export_feed_label_order``: ``x_east`` keeps
RadioSim's X as the file's ``x``, and ``x_north`` writes its Y there (the IAU
order CASA uses).  A
UVFITS export also states ``uvfits_antenna_numbers`` when the antenna numbers
include 0 and ``uvfits_precision`` for a double-precision result.  Pass them to
both ``check_result_format`` and ``save``. ``radiosim simulate`` and
``radiosim --config`` make this check themselves. See
:ref:`output-and-result-formats`.

Render the published result into one explicit directory:

.. code-block:: python

   plots = simulator.plot(
       plot_type="all",
       output_dir="output/plots",
       show=False,
       visibility_phase_unit="radians",
   )

The renderers consume ``result.time_grid``, ``result.frequencies_hz``, and the
published baseline order directly, and derive Stokes I as the sum of the two
parallel hands — ``XX + YY`` in the default linear basis, ``RR + LL`` in a
circular one.

Typed parameter construction
----------------------------

.. code-block:: python

   from pathlib import Path

   from radiosim import Simulator
   from radiosim.io.config import ExecutionConfig, PrecisionInput
   from radiosim.io.instrument_config import (
       BaselineSelectionConfig,
       InstrumentConfig,
       InstrumentLocationConfig,
       LayoutFileSourceConfig,
   )

   instrument = InstrumentConfig(
       source=LayoutFileSourceConfig(
           path=Path("antenna_layout_examples/hera_5.txt"),
           format="radiosim",
           telescope_name="HERA",
       ),
       location=InstrumentLocationConfig(
           longitude_deg=21.4283,
           latitude_deg=-30.72152,
           height_m=1051.69,
       ),
       default_diameter_m=14.0,
   )

   simulator = Simulator.from_parameters(
       instrument=instrument,
       baseline_selection=BaselineSelectionConfig(correlations="all"),
       channel_frequencies_hz=(100_000_000.0, 101_500_000.0),
       channel_widths_hz=(1_000_000.0, 1_000_000.0),
       start_time="2025-01-01T00:00:00",
       sky_model={
           "sources": [{"kind": "test_sources", "num_sources": 3}]
       },
       execution=ExecutionConfig(
           backend="numpy",
           precision=PrecisionInput(preset="double"),
           offline=True,
       ),
   )
   result = simulator.run(progress=False)
   assert result is simulator.result

After ``setup`` or ``run``, ``simulator.instrument`` is the canonical immutable
instrument, and ``antennas`` and ``baselines`` are canonical tuples. Results
include those exact tuples and a detached provenance snapshot.

Configuration file
------------------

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

   baseline_selection:
     correlations: all
     length_filter: null
     azimuth_ranges_deg: []

   obs_time:
     start_time: "2025-01-01T00:00:00"
     duration_seconds: 1.0
     time_step_seconds: 1.0
     exposure_rule: full_cadence

   obs_frequency:
     mode: explicit
     channel_frequencies_hz: [100000000.0, 101500000.0]
     channel_widths_hz: [1000000.0, 1000000.0]

   sky_model:
     sources:
       - kind: test_sources
         num_sources: 3

   execution:
     backend: numpy
     precision:
       preset: double
     simulator: rime
     offline: true

NumPy is the deterministic default. ``jax``, ``dask``, and ``auto`` are the
other selectable values (``jax`` also needs ``execution.jax.device``, and
``dask`` ``execution.dask.chunks``); ``numba`` is removed. ``auto`` deterministically
resolves to NumPy without importing or probing JAX. Selecting a backend proves
nothing about speed: one GPU has been measured, and it was faster than NumPy on
larger problems and slower on small ones, and so was JAX on a CPU with four
threads against NumPy on one. The standard gates use CPU-only JAX;
the isolated Linux ``gpu`` environment has the CUDA build. See
:doc:`user_guide/backends` for the measurements.

Next steps
----------

- :doc:`user_guide/configuration`
- :doc:`user_guide/instrument_resolution`
- :doc:`user_guide/configuration_support`
- :doc:`user_guide/beam_models`
- :doc:`api/simulator`
