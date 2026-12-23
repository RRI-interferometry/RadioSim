Result Viewer
=============

``radiosim view`` writes one HTML page for a finished run. The page is
self-contained: BokehJS is inlined, nothing is loaded from a CDN or any other
address, and it opens offline from a file. It reads a result; it never writes
into a run directory, never recomputes the visibility cube and never builds a
new result.

.. code-block:: bash

   radiosim view output/run/visibilities.h5 -o run-page.html --context result_only
   radiosim view output/run -o run-page.html --context rebuild_inputs --observability-channel 0

The same from Python:

.. code-block:: python

   from radiosim.visualization.result_viewer import build_result_view, write_result_view

   view = build_result_view("output/run", context="result_only")
   write_result_view(view, "run-page.html")

What it reads
-------------

``SOURCE`` is either

- a result HDF5 file (``.h5``), read with ``load_result_hdf5``, which checks
  ``scientific_sha256`` and ``provenance_sha256`` and refuses a partial file; or
- a staged run directory written by ``radiosim --config``. Its
  ``manifest.json`` is verified first (every listed artifact re-hashed, nothing
  unlisted at the top level), then ``resolved-config.yaml`` names the result
  file and format.

Only HDF5 results can be viewed. A summary JSON holds no cube, and UVFITS and
Measurement Set files hold neither the solver, backend, noise nor m-mode gate
records, so a run saved in those formats is refused with that reason. A run
directory without a saved result is refused too.

The page target must be a ``.html`` path outside the run directory. An existing
page is kept unless you pass ``--overwrite``.

The required choice: ``--context``
----------------------------------

The observability plan and the sky-model plots need the instrument, the beams
and the sky model, and a result file does not hold them. ``--context`` has no
default:

``result_only``
   Draw only what the result holds. The observability and sky sections say why
   they are empty.

``rebuild_inputs``
   Re-resolve the input document stored in the result's configuration
   provenance and run ``Simulator.setup()`` (instrument, beams, receptors, sky
   model; no solve). Nothing is drawn unless the rebuilt resolved configuration
   equals the stored one exactly, and the rebuilt instrument, baseline
   selection, beam state and receptor fingerprint equal the ones the result
   records. The resolved configuration names input files by path, so the second
   check is what catches an antenna or beam file edited since the run.

   The result records the sky only as its configuration (source kinds, options,
   file paths) and the solver's component counts, not the contents of a sky
   file. A sky file edited since the run is therefore not detected; the page
   says so.

   The plan is drawn for one channel. For a result with more than one channel,
   pass ``--observability-channel N``; without it the plan section is omitted
   and says which option draws it. The planner runs with the defaults of
   ``Simulator.plot_observability``, except the footprint step, which
   ``--observability-footprint-step SECONDS`` sets; the page states the step
   used.

   A long window is slow at the default 60 s step. Measured on 2026-12-23 on
   one full-sidereal m-mode result (macOS arm64, under load from other jobs):
   the page took 967 s at the default step, 92 s at 300 s, 63 s at 600 s, and
   7 s under ``result_only``. At 1800 s the planner refused that run
   (``visible_fraction must be in [0, 1]``, from ``Simulator.plan_observability``
   itself); the page then states the refusal.

What the page shows
-------------------

**Run.** ``scientific_sha256``, ``provenance_sha256``, the producer
``radiosim_version``, the solver record (and ``lmax``, ``mmax``,
``quadrature_nside`` and ``deficit_tolerance`` of an m-mode run), the backend
as ``actual_backend`` reports it, requested and actual precision, the result
dtype, the recorded timings, and the whole ``to_summary_snapshot()``.

**Visibility cube.** Shape, dtype, correlations, polarization basis, the time
and channel coverage, the baseline count and the phase centre.

**Resolved configuration.** A summary (instrument, baseline selection, sky
sources, beam model, receptors, enabled Jones terms) and the full stored
configuration, instrument, receptor and Jones snapshots in collapsed blocks.

**Run records.** The thermal noise record when the run added noise, the m-mode
truncation gate record when the solver was ``mmode``, and the Earth-orientation
record.

**Flags and NaN products.** Per correlation, the flagged, NaN and zero-weight
cell counts, and every baseline with a correlation flagged in every cell. The
products a single-feed antenna cannot form appear here.

**Selection explorer.** Baseline, correlation (the four products and Stokes I
as the parallel-hand sum), channel and time selection, with modulus and phase
against time at the chosen channel and against frequency at the chosen time.
Flagged samples are marked. The values are the stored visibilities in Jy; the
phase is wrapped, not unwrapped.

**Result plots.** Every renderer ``Simulator.plot()`` offers (antenna layout,
visibility against time, heatmaps, visibility against frequency), drawn by the
same functions, unchanged, from the loaded result.

**Observability plan** and **Sky model** under ``rebuild_inputs`` (see above).
The sky-model figures come from ``radiosim.visualization.sky`` and are embedded
as PNG images.

Size limits
-----------

Both limits are printed in the page header, and a reduction is stated where it
happens, never silently.

``--max-explorer-values`` (default 500 000)
   The number of complex visibilities, all four correlations counted, the
   explorer embeds, as float64 real and imaginary parts and the flags. A larger
   cube is reduced by a regular stride: each step widens the stride of the axis
   that keeps the most samples. The page states, per axis, how many of how many
   samples are shown and the stride. The values shown are the stored values of
   those samples, never averages.

``--max-renderer-baselines`` (default 32)
   The ``Simulator.plot`` renderers draw two figures per baseline, so above this
   count they are omitted with the counts. They are also omitted when the cube
   is above ``--max-explorer-values``. They are never fed a subset of the
   result.

Measured on 2026-12-23 (macOS arm64, Bokeh 3.8.0): the inlined BokehJS is
3.83 MB of every page. A 12-antenna run with 78 baselines, 40 times and
40 channels (499 200 complex values) gave a 5.2 MB page in 2.6 s, with the whole
cube in the explorer and the three per-baseline renderers omitted; selecting
another baseline or channel redraws at once. Bokeh compresses the arrays, so
the page grows by less than the 16 bytes per complex value they hold raw when
the cube compresses well; a noisy cube compresses less.

Why a standalone file and not a server
--------------------------------------

Every interaction the page has (selection, hover, zoom, hiding a legend entry)
runs in the browser, so no Python process is needed to view it, and the file can
be copied and opened anywhere. What that costs: the page cannot fetch a part of
a cube larger than what was embedded, cannot plan the observability for another
channel, and cannot redraw a sky-model figure at another frequency. Those are
chosen when the page is built; build another page to change them.
