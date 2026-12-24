Backends Module
===============

The ``radiosim.backends`` package provides a common array/backend abstraction.
Availability and selection do not by themselves prove end-to-end GPU execution
of a high-level simulation; one GPU (an RTX 3090) has been measured end to end
for ``rime``.  See :doc:`../user_guide/backends` for the execution boundary, the
two places that compile (the direct-sum contraction and the m-mode dense
stages), the measured NumPy/JAX-CPU/Dask comparison, the GPU
measurement, and how a document names its JAX device (``execution.jax.device``).

Backend Selection
-----------------

.. autofunction:: radiosim.backends.get_backend

.. autofunction:: radiosim.backends.list_backends

Base Backend
------------

.. automodule:: radiosim.backends.base
   :members:
   :exclude-members: precision
   :undoc-members:
   :show-inheritance:

NumPy Backend
-------------

.. automodule:: radiosim.backends.numpy_backend
   :members:
   :undoc-members:
   :show-inheritance:

JAX Backend
-----------

.. automodule:: radiosim.backends.jax_backend
   :members:
   :undoc-members:
   :show-inheritance:

Dask Backend
------------

.. automodule:: radiosim.backends.dask_backend
   :members:
   :undoc-members:
   :show-inheritance:

Benchmarks
----------

.. automodule:: radiosim.benchmarks.record
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: radiosim.benchmarks.harness
   :members:
   :undoc-members:
   :show-inheritance:

Example Usage
-------------

.. code-block:: python

   from radiosim.backends import get_backend, list_backends

   # Check availability in this environment.
   print(list_backends())

   # Resolve the current automatic backend strategy.
   backend = get_backend("auto")

   # Use the common array interface.
   x = backend.asarray([1, 2, 3])
   y = backend.sin(x)
   result = backend.sum(y)
