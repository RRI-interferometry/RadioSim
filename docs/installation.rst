Installation
============

The distribution is named ``pyradiosim``; the import name and the command
stay ``radiosim``. It is not on PyPI yet: no release has been uploaded. The
name ``radiosim`` on PyPI and on Read the Docs belongs to a different project;
``pip install radiosim`` installs that project, not this one.

Requirements
------------

- Linux x86-64, or macOS on Intel or Apple silicon. Windows is not supported.
- Python 3.11 or 3.12.

Install with Pixi
-----------------

The tested route is a clone with `Pixi <https://pixi.sh>`_, which installs the
locked environment the tests run in. It includes the CPU-only JAX backend,
Dask and the Measurement Set dependencies:

.. code-block:: bash

   git clone https://github.com/RRI-interferometry/RadioSim.git
   cd RadioSim
   pixi install
   pixi run test

Run commands inside the environment with ``pixi run``, for example
``pixi run radiosim --help``.

Other development commands are:

.. code-block:: bash

   pixi run lint
   pixi run check-format
   pixi run typecheck
   make -C docs clean html

Install with pip from GitHub
----------------------------

Without Pixi, pip can install from GitHub into a virtual environment:

.. code-block:: bash

   python -m venv .venv
   source .venv/bin/activate
   pip install "git+https://github.com/RRI-interferometry/RadioSim.git"

This was checked on 2026-12-08 on macOS (Apple silicon) with Python 3.12, at
commit ``0315ceb``: the ``radiosim`` command, ``radiosim init``,
``radiosim validate`` and a run worked. It gives the NumPy backend only; JAX,
Dask and Measurement Set support are in the Pixi environment. The sample files
in ``configs/`` and ``antenna_layout_examples/`` are not installed by pip.

Backends
--------

NumPy is always available. The JAX backend runs on CPU in the standard
environments and on an NVIDIA GPU in the Linux-only Pixi environment ``gpu``
(``pixi install -e gpu``). The device-named extras ``gpu``, ``gpu-cuda``,
``gpu-rocm`` and ``tpu`` were removed before ``0.3.0``. See
:doc:`user_guide/backends` for the execution boundary, the compilation
boundary, and the measured NumPy, JAX-CPU, GPU and Dask times.

Verify installation
-------------------

In ``pixi run python``:

.. code-block:: python

   import radiosim
   from radiosim.backends import list_backends

   print(radiosim.__version__)
   print(list_backends())

Run a configuration-only smoke test without backend/device or scientific-loader
construction:

.. code-block:: bash

   pixi run radiosim validate configs/config.yaml
