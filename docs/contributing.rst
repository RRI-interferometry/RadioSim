Contributing
============

We welcome contributions to RadioSim! This guide will help you get started.

Development Setup
-----------------

1. Fork and clone the repository:

   .. code-block:: bash

      git clone https://github.com/YOUR_USERNAME/RadioSim.git
      cd RadioSim

2. Install with pixi:

   .. code-block:: bash

      pixi install
      pixi shell

3. Run tests to verify setup:

   .. code-block:: bash

      pytest

Code Style
----------

We use the following tools:

- **ruff** - Linting
- **ruff format** - Code formatting
- **pyright** - Type checking

Run formatting and linting:

.. code-block:: bash

   ruff format src/ tests/
   ruff check src/ tests/
   pyright src/radiosim

Pre-v1 API Evolution Policy
---------------------------

RadioSim is pre-v1.0. Before the first stable major release, architectural
clarity and a coherent public API take priority over backward compatibility.
Misleading abstractions, transitional shims, private-surface leakage, and
configuration that silently does nothing should be removed directly.

Breaking API and configuration replacements are acceptable before v1.0. Do not
add a deprecation or compatibility path unless it is explicitly requested for
the change. Breaking changes must still be documented in the changelog or a
migration guide so users can update deliberately.

Type Checking
-------------

RadioSim keeps Pyright in strict mode. The current type debt is recorded as a
checked-in error ceiling, and ``pixi run typecheck`` fails if the strict error
total increases. This is a temporary no-increase policy; it does not make the
existing diagnostics acceptable or disable any diagnostic category. The
baseline also records the Pyright version so a checker upgrade cannot silently
change the measured debt.

Use ``pixi run typecheck-report`` to see the normal Pyright report. After fixing
type errors, run ``pixi run typecheck-update`` to lower the ceiling. The update
command refuses to raise it.

Release Metadata Checklist
--------------------------

``pyproject.toml`` ``project.version`` is the canonical release version. A
release change must update the Pixi workspace version, package ``__version__``,
and both Sphinx version fields in the same reviewable change. Verify the release
and lock metadata with:

.. code-block:: bash

   pixi run -- python -m pytest tests/unit/test_release_metadata.py
   pixi install --locked

Testing
-------

``tests/`` has five suites and two helper packages:

- ``tests/unit/`` - the bulk of the suite, one directory per package area.
- ``tests/integration/`` - end-to-end runs: the hybrid sky path, the Jones
  terms, and the CLI driven to an on-disk artifact. These gate.
- ``tests/characterization/`` - golden fingerprint and current-behavior pins,
  one module per tier. These gate.
- ``tests/performance/`` - benchmark checks, marked
  ``performance`` and ``slow``; run them with ``pixi run bench``. These never
  gate.
- ``tests/crossvalidation/`` - optional comparisons against other simulators,
  marked ``crossval`` and ``slow``: ``pyuvsim`` and the closed-form oracles
  (``test_closed_form_oracles.py``) in the ``crossval`` environment, and matvis, fftvis, codex-africanus, eht-imaging, hera_sim, CASA and OSKAR
  each in its own ``crossval-<name>`` environment with a task of the same name
  (``docs/user_guide/jones_terms.rst`` lists them). A module skips at import
  where its simulator is absent. These never gate.
- ``tests/fixtures/`` and ``tests/support/`` are shared helper packages, not
  suites; ``tests/support/repo_scan.py`` is the git-scoped file lister every
  repository scan uses instead of ``Path.rglob``.

Write tests for all new functionality:

.. code-block:: bash

   # Run all tests
   pytest

   # Run with coverage
   pytest --cov=radiosim --cov-report=html

   # Run specific tests
   pytest tests/unit/test_visibility.py
   pytest -k "test_gaussian"

Test markers:

- ``@pytest.mark.slow`` - Slow tests
- ``@pytest.mark.gpu`` - GPU-required tests
- ``@pytest.mark.integration`` - Integration tests

Cross-Validation Runs
---------------------

Two jobs run ``tests/crossvalidation/``. Neither gates anything.

``.github/workflows/crossval.yml`` runs on a GitHub-hosted Linux runner every
Monday and by hand (Actions, "Cross-validation", "Run workflow"), never on a push
or a pull request. It installs only the ``crossval`` environment and runs the
``pyuvsim`` comparison, the closed-form oracles, and the slow tests outside
``tests/crossvalidation/``, which ``ci.yml`` deselects. GitHub starts a schedule
from the default branch only, and stops it after 60 days without repository
activity. The result table is on the run's summary page; the JUnit and JSON files
are its ``crossval-results`` artifact, kept for 30 days.

The other reference simulators need an environment each, and OSKAR a source
build, so ``tests/crossvalidation/checkpoint.sbatch`` runs all eight
(``pyuvsim`` included) as one Slurm job. Submit it by hand from the root of the
checkout to test, before merging work that can change visibilities:

.. code-block:: bash

   sbatch tests/crossvalidation/checkpoint.sbatch              # all of them
   sbatch tests/crossvalidation/checkpoint.sbatch casa oskar   # only these

It writes one ``<name>.json`` per simulator and a ``summary.md`` under
``output/crossval-checkpoint/<commit>-<job>/``; the comments at the top of the
script list the other files and the settings. On one machine the same runs are
``pixi run -e crossval crossval`` and ``pixi run -e crossval-<name>
crossval-<name>``.

Read the tables this way. ``passed`` means at least one test passed and none
failed or was skipped. ``SKIPPED`` counts as a failure, because a module skips at
import when its simulator is missing or broken. ``no result`` means the
environment, the build or pytest itself failed, and the line below the table says
which. ``xfail`` counts disagreements recorded in the tests as strict expected
failures: once such a defect is fixed the test reports ``XPASS(strict)`` and the
run fails until its marker is removed. "Residuals" spans the residuals of the
passing tests; each test bounds its own, so compare them with
:doc:`user_guide/jones_terms` rather than with one another. A red run needs
somebody to look at it, but it does not block a merge by itself.

Catalogue Health Check
----------------------

The network catalogue loaders read tables that other people serve: the
VizieR point catalogues and RACS through CASDA TAP. A served table can be
renamed or dropped, and a column can disappear or change type (CASDA replaced
the RACS tables RadioSim first read). The test suite never touches the
network, so it cannot see this. ``tools/check_catalogue_health.py`` does, and
is run by hand, outside every test gate:

.. code-block:: bash

   pixi run catalogue-health -- --vizier-host vizier.cfa.harvard.edu

``--vizier-host`` is required, as for every VizieR load; ``--timeout`` sets
the CASDA request timeout in seconds (default 120). The script reads the
loader registry metadata, so a new catalogue entry or a new column field is
checked without any change to it. For every table an entry reads, it asks the
service for the table's columns and reports, one line per table:

- ``TABLE MISSING``: no table of the recorded name, with the service's own
  message;
- ``COLUMN MISSING``: a column the loader reads is not served;
- ``TYPE CHANGED``: a column is served with a type the loader does not read.
  The recorded types are the ones the loader code needs: an integer flux
  column (``CatalogFluxColumn.integer``) as integers and other flux columns
  as floating point, text for positions declared sexagesimal and for text
  rules, flags and image names, integers for integer rules, and numbers
  elsewhere.

A ``GAP`` line names a network service that a registered loader declares and
the script has no checker for; services that only download data files
(``pygdsm_data``, ``pysm3_data``) are listed in the script as having no
table to check. The exit status is 0 when everything is as recorded, 1 when
any drift was found, and 2 when there is no drift but something could not be
checked (a service error or a gap). The comparison and the answer readers are
tested offline, with recorded answers, in
``tests/unit/test_catalogue_health_tool.py``.

Documentation
-------------

Update documentation for new features:

1. Add docstrings (NumPy style)
2. Update relevant .rst files
3. Build and verify:

   .. code-block:: bash

      cd docs
      make html
      open _build/html/index.html

Docstring Format
^^^^^^^^^^^^^^^^

Use NumPy-style docstrings:

.. code-block:: python

   def calculate_visibility(
       instrument: SolverInstrumentView,
       source_arrays: Mapping[str, np.ndarray],
       time_grid: ObservationTimeGrid,
       frequencies: np.ndarray,
   ) -> np.ndarray:
       """
       Calculate visibilities for given baselines and sources.

       Parameters
       ----------
       instrument : SolverInstrumentView
           Canonical selected instrument and baseline view.
       source_arrays : Mapping[str, np.ndarray]
           Prepared point-source arrays.
       time_grid : ObservationTimeGrid
           Exact canonical integration sample centers.
       frequencies : np.ndarray
           Frequency array in Hz.

       Returns
       -------
       np.ndarray
           Receptor visibilities, shape (time, baseline, frequency, 2, 2).

       Examples
       --------
       >>> vis = calculate_visibility(instrument, sources, time_grid, freqs)
       >>> print(vis.shape)
       (2, 100, 50, 2, 2)

       Notes
       -----
       Uses the RIME formalism for visibility calculation.
       """

Pull Request Process
--------------------

1. Create a feature branch:

   .. code-block:: bash

      git checkout -b feature/amazing-feature

2. Make changes and commit:

   .. code-block:: bash

      git add .
      git commit -m "Add amazing feature"

3. Push and create PR:

   .. code-block:: bash

      git push origin feature/amazing-feature

4. Ensure CI passes
5. Request review

Commit Messages
^^^^^^^^^^^^^^^

Use conventional commits:

- ``feat:`` New feature
- ``fix:`` Bug fix
- ``docs:`` Documentation
- ``test:`` Tests
- ``refactor:`` Code refactoring
- ``perf:`` Performance improvement

Example: ``feat: add ionosphere Jones term``

Issue Reports
-------------

When reporting issues, include:

1. RadioSim version (``radiosim --version``)
2. Python version
3. Operating system
4. Minimal reproducible example
5. Full error traceback

Feature Requests
----------------

For feature requests:

1. Check existing issues first
2. Describe the use case
3. Propose implementation if possible

Code of Conduct
---------------

- Be respectful and inclusive
- Focus on constructive feedback
- Help others learn and grow

Questions?
----------

- Open a GitHub issue
- Check existing documentation
- Review closed issues for solutions
