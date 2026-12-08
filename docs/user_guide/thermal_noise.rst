Thermal Noise
=============

A ``noise:`` section adds thermal noise to the finished visibility cube.
Without the section a run adds no noise and its ``scientific_sha256`` and
``provenance_sha256`` are what they were before the section existed.

Noise is added after the solve, on the host, in NumPy. It is not a Jones term.
It runs the same way for the ``rime`` solver on point, HEALPix and hybrid skies,
for every backend, and for ``mmode`` (see below).

The physics
-----------

For correlation ``ab`` on baseline ``pq`` the complex noise has

.. code-block:: text

   E|n|^2 = P_pa * P_qb / N        N = dnu * tau

``dnu`` is the noise bandwidth: the channel width, or the channel width times
``bandwidth_factor`` when you give one. ``tau`` is the integration time of the
sample. ``P`` is the power of one receptor. The real and imaginary parts each
carry half of ``E|n|^2``. Both widths come from the run's own grids, the same
values the result records.

RadioSim works in the ``sum`` convention (``XX = I/2``). One receptor sees half
of an unpolarized source, so its receiver power is ``SEFD/2``. Every
per-correlation sigma is therefore half the textbook value
``SEFD / sqrt(dnu tau)``, which belongs to the ``avg`` convention. Stokes I is
the same in both: ``XX + YY`` has complex sigma ``SEFD / sqrt(2 dnu tau)``.
An ``avg`` export doubles every visibility and every sigma, so the file lands
on the textbook numbers.

Two choices set ``P``:

- ``sky_temperature: run_autocorrelations``: ``P_pa = V_pp,aa + SEFD/2``,
  where ``V_pp,aa`` is the run's own noiseless parallel-hand autocorrelation.
  The sky enters through the beam the run uses, so the noise follows the LST
  and the frequency. This needs no beam area. It assumes
  ``A_e * Omega_A = lambda^2`` for that beam. A point-source sky gives an
  autocorrelation far below the real sky temperature; add a diffuse component
  for realistic levels.
- ``sky_temperature: excluded``: ``P_pa = SEFD/2``, the receiver only.

Baseline ``pq`` uses both antennas' powers, so antennas with different skies or
receivers are handled exactly.

When the sky is included and the baseline selection does not publish an
autocorrelation the noise needs (``correlations: cross``, or a length filter
that drops the autos), RadioSim solves those autocorrelations itself, with the
same solver, backend and inputs, and does not publish them. A ``jones: M``
closure error is left out of that solve: it is set per published baseline and
has no entry for an autocorrelation. The noise record lists the antennas as
``internal_autocorrelation_antennas``.

Autocorrelations
----------------

``autocorrelations`` is required when the selection can publish an
autocorrelation and refused when ``correlations`` is ``cross``. There is no
default:

- ``noise_and_receiver_bias`` (as OSKAR does): a parallel-hand auto gets real
  noise with variance ``P^2 / N`` and keeps an imaginary part of exactly zero;
  the cross-hand auto gets complex noise with ``E|n|^2 = P_a P_b / N`` and
  ``YX = conj(XY)`` exactly.
- ``receiver_bias_only`` (as hera_sim does): no noise, sigma zero.

Both add the receiver-power bias ``SEFD/2`` to each published parallel-hand
auto. The noiseless auto already holds the sky part.

The receiver
------------

Give exactly one of:

- ``sefd_per_receptor_jy``: the SEFD of one receptor in Jy. Never a Stokes I
  SEFD.
- ``t_rx_k`` with ``effective_area_m2``: the receiver temperature in K and the
  effective area in m^2. RadioSim uses ``SEFD = 2 k_B T_rx / A_e``.

Each antenna's two receptors share the value. Each quantity is a number, an
inline table, or a CSV file:

.. code-block:: yaml

   receiver:
     sefd_per_receptor_jy:
       default: 400.0
       antennas:
         3: 450.0
         5:
           frequencies_hz: [1.0e+8, 1.5e+8, 2.0e+8]
           values: [500.0, 470.0, 455.0]
       interpolation: linear

.. code-block:: yaml

   receiver:
     t_rx_k:
       file: receiver_temperature.csv
       interpolation: exact
     effective_area_m2: 150.0

A file has the header ``antenna_number,frequency_hz,value``. ``*`` in the
antenna column is the default for every antenna not listed; ``*`` in the
frequency column is a value for every channel. One antenna uses either one
``*`` row or frequency rows, never both. Lines starting with ``#`` are skipped.
A relative path is resolved against the configuration's directory.

.. code-block:: text

   antenna_number,frequency_hz,value
   *,*,50
   3,1.0e8,62
   3,2.0e8,58

``antennas`` is keyed by antenna number. Write the number bare (``3:``), as
above; a quoted ``"3":`` and a mapping passed to ``Simulator.from_mapping``
with the text ``"3"`` mean the same antenna. Any other spelling (``"03"``,
``"+3"``, ``"3.0"``) and two keys for one antenna (``3:`` and ``"3":``) are
refused. Write YAML floats with a decimal point and a signed exponent
(``1.0e+8``): RadioSim's YAML reader keeps ``1e8`` and ``1.0e8`` as text, which
a number field refuses.

``interpolation`` is required for a file and for an inline frequency table, and
refused when every inline value is a single number. ``exact`` needs every
channel to be a table frequency (to a relative ``1e-12``). ``linear``
interpolates inside the table. No table is extrapolated. Every antenna needs a
value, and a table entry for an antenna the instrument does not have is
refused. These checks run in ``setup()``, before any beam, sky or solver work.

The generator
-------------

``generator: radiosim.philox4x32-10.box-muller.v1`` is Philox4x32-10 with
RadioSim's own float64 Box-Muller. The key comes from ``seed``. Each draw is
counted by ``(time index, channel index, antenna p, antenna q, correlation
product)``, so a draw depends only on its own cell. The noise does not change
with the backend, the worker count, the time partition, or which other
baselines the selection holds. With ``sky_temperature: excluded`` the noise is
bit-identical across NumPy, JAX and Dask. With the sky included it follows the
noiseless autocorrelations, which agree to the existing backend parity
(``rtol = 1e-12`` for JAX on CPU).

The result
----------

- ``visibilities`` is the noisy cube. The noise is added in complex128 and the
  sum is rounded once to the result dtype.
- ``weights`` stays a sample count (1).
- ``noise_sigma`` is the ``(T, B, F, 4)`` standard deviation of the complex
  noise in Jy, ``sqrt(E|n|^2)``, zero where no noise was added. It is not the
  sigma of one real or imaginary part; see `Which sigma is where`_.
- ``noiseless_visibilities`` is the noiseless cube when
  ``store_noiseless: true``, and ``None`` when ``false``. The choice is
  required.
- ``noise`` is the noise record: generator, seed, model, the resolved
  receiver table, the two choices, ``bandwidth_factor``, the internal
  autocorrelation antennas, and ``noiseless_scientific_sha256``.

``scientific_sha256`` covers the noisy cube, the noise record and the sigma.
``noiseless_scientific_sha256`` is the digest the same run has without the
``noise:`` section. Two runs that differ only in the seed share it, and a
reader can check a noisy file against its noiseless parent. A stored noiseless
cube must reproduce that digest when it is read back.

Files
-----

- HDF5: an optional ``noise/`` group with ``record_json``, ``sigma`` and, when
  stored, ``noiseless_visibilities``. ``sigma`` is ``noise_sigma``, the
  complex sigma.
- UVFITS and Measurement Set: ``weights_export`` decides what the weights
  mean. It is required. Both choices use the per-part sigma ``sigma_part``
  described below, in the file's own convention.

  - ``sample_count``: the weights are the sample count (1), and so is the
    Measurement Set ``WEIGHT``. ``SIGMA_SPECTRUM`` holds ``sigma_part`` and
    ``SIGMA`` its median over channels.
  - ``inverse_variance``: the weights (UVFITS weights, Measurement Set
    ``WEIGHT_SPECTRUM``) are ``1 / sigma_part^2`` of the file's own
    visibilities, so an ``avg`` file quarters them. ``SIGMA_SPECTRUM`` holds
    ``sigma_part`` and ``SIGMA`` its median over channels, and the row
    ``WEIGHT`` is exactly ``SIGMA^-2``. With an even channel count that is not
    the median of ``WEIGHT_SPECTRUM``.

  The projection record in the file's HISTORY names the choice as
  ``noise_weights_export``. ``read_uvfits`` and ``read_measurement_set``
  return it as ``weights_meaning`` and undo the ``avg`` factor on the weights
  as they do on the visibilities, so the weights they return are
  ``1 / sigma_part^2`` of the ``sum`` visibilities they return.

  ``inverse_variance`` with ``receiver_bias_only`` autocorrelations is refused
  when the selection can publish autos, because those autos have no noise.

- Summary JSON: a ``noise`` block with the choices, the parent digest and the
  sigma range.

Which sigma is where
^^^^^^^^^^^^^^^^^^^^

Two sigmas describe the same noise:

- ``noise_sigma`` (the result, HDF5 ``noise/sigma``, the summary JSON) is the
  sigma of the complex noise, ``sqrt(E|n|^2)``.
- ``sigma_part`` (Measurement Set ``SIGMA_SPECTRUM`` and ``SIGMA``, and the
  inverse-variance weights of both formats) is the sigma of one real or
  imaginary part. This is CASA's meaning: its "Data Weights" page starts a
  cross-correlation at ``SIGMA = 1/sqrt(2 dnu dt)`` and an autocorrelation at
  ``1/sqrt(dnu dt)``, with ``WEIGHT = 1/SIGMA^2``
  (https://casadocs.readthedocs.io/en/latest/notebooks/data_weights.html),
  and ``statwt`` sets the weight from the mean of the real-part and
  imaginary-part variances
  (https://casadocs.readthedocs.io/en/v6.6.0/api/tt/casatasks.manipulation.statwt.html).

Where the noise is complex, on every correlation of a cross baseline and on the
cross-hand correlations of an autocorrelation, the variance splits evenly
between the parts, so ``sigma_part = noise_sigma / sqrt(2)``. A parallel-hand
autocorrelation is real: all its noise is in the real part, so
``sigma_part = noise_sigma``. Under ``avg`` both double in the file.

m-mode
------

``mmode`` runs the same post-solve stage. It is refused with
``mmode_noise_internal_autocorrelations`` when the sky is included and the
selection does not publish every autocorrelation the noise needs, because the
m-mode solver cannot solve those autocorrelations separately. Select
``correlations: all``, use ``sky_temperature: excluded``, or use ``rime``.

A complete section
------------------

.. code-block:: yaml

   noise:
     seed: 20261208
     generator: radiosim.philox4x32-10.box-muller.v1
     model: independent
     receiver:
       sefd_per_receptor_jy: 400.0
     sky_temperature: run_autocorrelations
     autocorrelations: noise_and_receiver_bias
     store_noiseless: true
     weights_export: sample_count

Not yet available: correlated noise between the products of one baseline
(a polarized sky or leakage correlates them), the strong-source correction,
different values for the two receptors of one antenna, deriving ``A_e`` from
the beam's solid angle, and an OSKAR bit-compatible generator.
