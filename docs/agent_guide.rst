Guide for AI Agents Using RadioSim
==================================

This page is for an AI agent (or a person) that *runs* RadioSim: writes a
configuration, checks it, runs it and reads the result. Developer rules for
changing RadioSim itself are in ``AGENTS.md`` and :doc:`contributing`.

Every command and example on this page was run against RadioSim 0.4.0 on
2026-12-05 (macOS, NumPy backend). On 2026-12-23 the ones that need no network
and no long run were run again against 0.5.0 (macOS arm64, NumPy backend) with
the same results: the ``reference.json`` example, ``generate_reference.py
--check``, ``init``, ``validate`` (the template, the template switched to
``mmode``, and the ``gleam`` and ``vlass`` examples below), config mode, the
result example and the offline refusal of a catalogue load. Not re-run, so
last checked against 0.4.0: ``radiosim status``, ``catalogue-health``, the
``load_gleam`` example, the refusal of a VizieR load with no ``region``, the
``diffuse_sky`` cache behaviour, and the m-mode template solve. In a source
checkout, prefix the commands with ``pixi run``.

Read the generated reference, not this page, for facts
------------------------------------------------------

Schema fields, loader options and solver rules change between releases. They
are emitted from the code into ``docs/generated/reference.json`` (format
``radiosim.reference.v1``) and rendered into the documentation tables:

* ``config_schema``: the input schema, ``RadioSimConfig.model_json_schema()``.
  Top-level sections: :doc:`user_guide/configuration`, "Complete document".
* ``loaders``: every sky loader with its aliases, network services and
  options; each option says whether a load needs it (``required`` is
  ``true``, ``false``, ``"depends on kind"`` or ``"unknown"``, with
  ``required_by``). Tables: :doc:`user_guide/sky_models`, "Available Sky
  Models".
* ``vizier_row_selections``: the named row selections of each VizieR
  catalogue. Table: :doc:`user_guide/sky_models`, "Catalogue Load
  Conventions".
* ``solvers`` and ``execution_simulator_values``: ``rime`` and ``mmode``,
  their config-time rules and run-time refusals with the exact messages.
  Tables: :doc:`user_guide/configuration`, "m-mode rejection contract".

For example, the options of the ``gleam`` loader and whether each is needed:

.. code-block:: python

   import json

   reference = json.load(open("docs/generated/reference.json"))
   gleam = next(entry for entry in reference["loaders"] if entry["name"] == "gleam")
   for option in gleam["options"]:
       print(option["config_key"], option["required"], option.get("required_by", ""))

From a source checkout, ``python tools/generate_reference.py`` prints the same
JSON for the installed code, and ``--check`` exits 1 when
``docs/generated/`` is stale.

Write a configuration and validate it
-------------------------------------

Start from the template rather than from memory. ``init`` writes a runnable
configuration and the antenna layout it names into an **existing** directory:

.. code-block:: bash

   radiosim init -o run1/config.yaml
   radiosim validate run1/config.yaml

The template is offline: five antennas, ten synthetic ``test_sources``, three
channels, the ``rime`` solver on the NumPy backend. Relative paths in a
document resolve against the document's own directory. Unknown fields are
rejected, and so are fields that are legal alone but not together.

``radiosim validate`` exits 0 when the document passes and 1 when it does
not, and lists the issues it found. It checks the schema and
cross-field rules, the instrument, baseline selection, receptors, Jones
terms, beam assignments and plans, the m-mode public scope, and the workflow
output settings. It downloads nothing, loads no sky or beam file and writes
nothing, so it ends with a "Not checked" list: what setup still builds or
loads and can still reject. Read that list. It names, per run:

* each sky source (loaded at setup; its contents decide the sky-representation
  checks and, under ``mmode``, the spectrum and source-shape checks; a source
  that needs a network service says so, for example "needs VizieR");
* the beam evaluators and the backend;
* under ``mmode``, the frame certificate and the truncation gate, which are
  evaluated during the solve.

Two refusals seen only at setup, not by ``validate``, on 2026-12-05: a VizieR
catalogue load with no ``region``, ``max_rows`` or ``allow_full_catalog``
("requires region=..., max_rows=..., or allow_full_catalog=True before
downloading from VizieR"), and any catalogue loader under
``execution.offline: true`` ("No internet connection"). ``diffuse_sky`` and
``pysm3`` run offline when their data files are in the local cache.

Pick a solver
-------------

``execution.simulator`` is ``rime`` (the default) or ``mmode``.

* ``rime`` is the direct RIME sum over point, HEALPix and hybrid skies on an
  ordinary UTC time interval. The generated rules refuse only two things under
  it: an ``execution.mmode`` block and ``obs_time.mode: full_sidereal``. Use it
  unless you need ``mmode``.
* ``mmode`` is the m-mode full-sidereal harmonic forward model. It needs an
  ``execution.mmode`` block and ``obs_time.mode: full_sidereal``, and takes a
  narrower scope: among other limits, no Jones term that changes with time
  (:ref:`which ones <mmode-jones-scope>`). Sources that rise and set are accurate to
  several per cent at a small ``lmax``, one whose track runs beside the horizon
  is refused by the truncation gate (:ref:`measured <mmode-horizon-sources>`), and
  ``execution.mmode.deficit_tolerance`` must say how much is acceptable. The full list of what it refuses is generated
  (see above); the
  config-time rules fail in ``validate``, and the payload rules raise
  ``UnsupportedConfigError`` at ``run()``, after setup and before the solve.
  A solve whose harmonic sum has not converged raises
  ``MModeTruncationGateFailed`` instead of returning a result.

Changing only ``execution.simulator`` to ``mmode`` in the template fails
``validate`` with two issues: ``execution.mmode`` missing and ``obs_time.mode``
not ``full_sidereal``. The block and time grid shown in
:doc:`user_guide/configuration` ("The m-mode block", "The full-sidereal time
variant") fix both. When a document is refused under ``mmode``, use ``rime``.
An m-mode solve is much slower: the template with that block (``lmax: 64``,
257 sidereal samples) passed ``validate`` but had not finished its solve after
30 minutes on one core of the machine this page was checked on, where the
``rime`` template runs in under a second.

Run it
------

From the command line, config mode runs the document and its ``workflow``
section:

.. code-block:: bash

   radiosim --config run1/config.yaml

For the template this publishes ``run1/output/starter/`` holding
``visibilities.h5`` (the result), ``resolved-config.yaml`` and
``manifest.json``. The exit status is 0 on success and 1 on failure.

From Python, ``Simulator.from_yaml`` resolves the same document but does not
execute ``workflow``: nothing is saved or plotted unless you call
``Simulator.save`` or ``Simulator.plot``.

Read the result and its provenance
----------------------------------

.. code-block:: python

   from radiosim import Simulator
   from radiosim.io import load_result_hdf5

   result = Simulator.from_yaml("run1/config.yaml").run(progress=False)

   print(result.visibilities.shape)  # (time, baseline, frequency, correlation)
   print(result.correlations, result.polarization_basis, result.pol_convention)
   print(result.frequencies_hz, result.time_grid.to_mjd())
   print(result.solver.solver, result.solver.sky_representation)
   print(result.backend.actual_backend, result.backend.result_dtype)

   saved = load_result_hdf5("run1/output/starter/visibilities.h5")
   print(saved.solver.solver, saved.radiosim_version)
   print(saved.scientific_sha256 == result.scientific_sha256)
   print(result.scientifically_equal(saved))

For the template this prints ``(2, 15, 3, 4)``, the labels ``XX XY YX YY``
in basis ``linear_xy`` with ``pol_convention`` ``sum``, ``rime`` on
``point_sources``, ``numpy-cpu`` and ``complex128``, and ``True`` for both
comparisons. Points to keep:

* Read the correlation labels from ``result.correlations``; a circular array
  gives ``RR RL LR LL``. ``pol_convention`` is always ``sum``: Stokes I is
  ``XX + YY`` (or ``RR + LL``), which ``result.stokes_i()`` returns.
* ``scientific_sha256`` covers the numbers (visibilities, flags, weights and
  coordinates); ``provenance_sha256`` adds the run metadata, the package
  version among it. Compare runs by the first. See :doc:`api/result`.
* The in-memory result carries ``resolved_config``,
  ``configuration_provenance``, ``solver``, ``backend``, ``instrument``,
  ``selection``, ``beam_state``, ``receptors``, ``jones``, ``performance``
  and ``history``. A file read back with ``load_result_hdf5`` renames seven
  of them to mappings: ``resolved_config_snapshot``,
  ``configuration_provenance_snapshot``, ``solver_snapshot``,
  ``backend_snapshot``, ``instrument_snapshot``, ``selection_snapshot`` and
  ``beam_snapshot`` (for ``beam_state``); its ``solver`` property also
  rebuilds the typed record. ``receptors``, ``jones``, ``performance`` and
  ``history`` keep their names, and there is no ``*_snapshot`` form of them.
* Measurement Set and UVFITS exports need choices with no default
  (``export_pol_convention`` and others): see
  :ref:`output-and-result-formats`.

Catalogue caveats
-----------------

The catalogue loaders (``gleam``, ``nvss``, ``vlass``, ``racs`` and the others
listed as ``network_services`` in the reference) download at setup.

* **Network.** Check the services first with
  ``radiosim status --vizier-host vizier.cfa.harvard.edu``. A document with
  ``execution.offline: true`` passes ``validate`` and fails at setup. A load
  the server refuses names the HTTP status.
* **Two source shapes.** Some kinds take their options at the source's top
  level (``kind: gleam`` with ``flux_limit: ...`` beside it), others inside an
  ``options:`` mapping (``kind: vlass`` with ``options: {flux_limit: ...}``).
  The generated schema does not yet say which kind takes which, so copy the
  catalogue's example from :doc:`user_guide/sky_models`. ``validate`` rejects
  the wrong shape, but for ``vlass`` written flat it reports only that
  ``options.vizier_host`` is missing.
* **No default host or conventions.** ``vizier_host`` has no default, and
  neither do the choices that change what loads (``flux_quantity``,
  ``position_frame``, ``spectral_index``, ``row_selection``, ``source_sizes``
  and the others named
  in the reference). ``validate`` names each one that is missing: for
  ``gleam``, ``flux_quantity``, ``position_frame``, ``spectral_index`` and
  ``vizier_host``; for ``vlass`` (with a host), ``flux_quantity``,
  ``row_selection``, ``position_frame``,
  ``spectral_index`` and ``source_sizes`` with the values each accepts. What
  each choice means is in :doc:`user_guide/sky_models`, "Catalogue Load
  Conventions".
* **Bounded queries.** A load needs ``region``, ``max_rows`` or
  ``allow_full_catalog``. ``max_rows`` gives an incomplete sample that may
  differ between identical requests; the load warns. Prefer a ``region``
  (:doc:`user_guide/sky_models`, "Sky Regions") when the sample must be
  complete down to the flux limit.
* **The load report is not in the result.** The loader writes what it chose
  and how many rows each choice decided to the sky model's
  ``provenance.notes``; the result file keeps only the option values (in
  ``resolved_config_snapshot``). To read the report, call the loader:

  .. code-block:: python

     from radiosim.core.precision import PrecisionConfig
     from radiosim.core.sky.loaders import load_gleam

     sky = load_gleam(
         catalog="gleam_egc",
         flux_limit=5.0,
         max_rows=200,
         vizier_host="vizier.cfa.harvard.edu",
         flux_quantity="peak",
         position_frame="icrs",
         spectral_index="catalogue",
         missing_spectral_index=-0.8,
         precision=PrecisionConfig.double(),
     )
     print(len(sky.point.flux), sky.provenance.notes)

* **Flux limits, hosts and empty answers.** How the flux cut treats rows at
  the limit, why a host may not answer, and when an empty answer loads as an
  empty model are in :doc:`user_guide/sky_models`, "VizieR Flux Limits".
* **Service drift.** From a source checkout,
  ``pixi run catalogue-health -- --vizier-host vizier.cfa.harvard.edu``
  checks that every table and column the loaders read is still served (exit
  0 when all are; see :doc:`contributing`, "Catalogue Health Check").
