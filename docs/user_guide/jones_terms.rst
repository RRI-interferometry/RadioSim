Jones terms
===========

This page documents every Jones term RadioSim can actually apply: its
mathematics, its units, its citation, and the configuration that enables it.
A term that is not on this page is not implemented, and configuring it is a
parse error rather than a silent no-op.

See :doc:`jones_matrices` for the chain algebra and the receptor terms, and
:doc:`configuration` for where the ``jones:`` section sits in a document.

.. contents::
   :local:
   :depth: 2


What is implemented today
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 10 30 25 35

   * - Term
     - Effect
     - Configured by
     - Status
   * - ``K``
     - Geometric phase delay
     - not configurable
     - always applied, per baseline
   * - ``E``
     - Primary beam voltage pattern
     - ``beams:``
     - always applied
   * - ``C``
     - Receptor basis and static feed rotation
     - ``receptors:``
     - always applied
   * - ``H``
     - Reporting-basis transform
     - ``receptors.output_basis``
     - always applied
   * - ``G``
     - Complex electronic gain
     - ``jones.G``
     - implemented
   * - ``B``
     - Frequency-dependent bandpass
     - ``jones.B``
     - implemented
   * - ``Rc``
     - RF cable reflection ripple
     - ``jones.Rc``
     - implemented
   * - ``Kd``
     - Instrumental delay offset
     - ``jones.Kd``
     - implemented
   * - ``X``
     - Cross-hand phase and delay
     - ``jones.X``
     - implemented
   * - ``D``
     - Polarization leakage
     - ``jones.D``
     - implemented
   * - ``P``
     - Receptor frame (celestial, az/za, Ludwig-3)
     - ``receptors.frame`` (solver-owned; no ``jones:`` block)
     - implemented
   * - ``T``
     - Tropospheric delay and opacity
     - ``jones.T``
     - implemented
   * - ``Z``
     - Ionospheric phase and Faraday rotation
     - ``jones.Z``
     - implemented
   * - ``M``
     - Per-baseline multiplicative closure error
     - ``jones.M``
     - implemented, **not** a chain term
   * - ``Q``
     - Time and bandwidth smearing
     - ``jones.Q``
     - implemented, **not** a chain term

Every term RadioSim exports is on that table, and every one of them runs. The
last two, ``M`` and ``Q``, are not matrix-chain terms at all: they are
baseline-dependent and apply by **Hadamard product** — element by element —
rather than by matrix multiplication, and they cannot be added to a Jones chain
even programmatically.


The ``jones:`` section
----------------------

Every optional term is absent by default, and an absent term is not in the
chain at all. A configuration with no ``jones:`` section therefore selects the
empty optional-term inventory. The always-present beam, receptor, reporting
basis, and geometric factors remain active. Two otherwise identical runs on
the same current source produce the same values and ``scientific_sha256``;
The east-X receptor binding deliberately changed polarized linear results relative to releases
whose zero-rotation linear receptor was the identity.

Two rules follow from that, and both are enforced:

* There is no ``enabled: false``. To disable a term, remove its block. ``P``
  is the one block with an ``enabled`` key at all — it has no other parameter —
  and writing ``false`` there is rejected with the same "remove it" message.
* A block whose resolved parameters make the term exactly the identity is
  **rejected**. A term that cannot change the visibilities is indistinguishable
  from no term, and accepting one would reintroduce the silent-no-op behaviour
  this section exists to remove.

A ``jones:`` key that is present but configures nothing is likewise rejected,
because an empty section is a statement of intent the document does not carry
out — usually a deleted term or a mis-indented key.

Units are never implicit: every angle field ends in ``_rad`` or ``_deg``, every
frequency in ``_hz``. A complex number is written ``[re, im]``, never as a
Python complex literal and never as a string. A field that accepts a complex
value also accepts a bare real number.

Feed coordinates are physical. In the canonical chain
``H G B Rc Kd X D C``, the ``G``, ``B``, ``Rc``, ``Kd``, ``X`` and ``D``
parameters are expressed in the antenna's native receptor rows. For a native
linear antenna, feed 0 is X/east and feed 1 is Y/north; for a native circular
antenna they are R and L. ``C`` maps the canonical sky ``(North, East)`` columns
into those rows, and ``H`` maps the native rows into the requested output basis.
Do not swap feed-asymmetric configuration values to compensate for sky-axis
order.

.. note::

   YAML 1.1 requires a **signed** exponent for a float in scientific notation.
   Write ``1.0e+8``, not ``1.0e8``: the second parses as a *string* and is
   rejected with a type error.


.. _jones-value-convention:

The value convention of typed complex values
--------------------------------------------

A complex number typed into ``G``, ``B``, ``X``, ``D`` or ``M`` has a sign
convention, and the two places such numbers usually come from hold visibilities
that are complex conjugates of each other. ``jones.value_convention`` says
which one the document's values are written in:

.. code-block:: yaml

   jones:
     value_convention: casa_disk   # casa_disk | pyuvdata; no default
     G:
       phase_error_rad: 0.3

``casa_disk``
    RadioSim's internal convention: the one its in-memory cube, its HDF5 file
    and its summary use, :math:`V_{pq} = \sum_s J_p B_s J_q^H
    e^{-2\pi i(ul + vm + w(n-1))}` with an :math:`e^{+i\omega t}` time
    dependence. The Measurement Set and UVFITS files RadioSim writes hold this
    cube times one scalar per (row, channel), common to the four correlations
    (measured on the run described below: 5.2e-8 for the Measurement Set and
    2.1e-16 for UVFITS, as the largest departure of ``XY``, ``YX`` and ``YY``
    from that scalar times the in-memory cell, relative to the largest file
    amplitude), so CASA reads those files in this convention. Values are used
    as typed.
``pyuvdata``
    The convention of a pyuvdata ``UVData`` object — the object pyuvdata makes
    when it reads RadioSim's UVFITS or Measurement Set, the object RadioSim's
    writers build internally, and any UVH5 file written from it — and of
    hera_sim, which corrupts such objects. They hold the complex conjugate of
    the internal cube. Before any matrix is built, every complex ``G``, ``B``,
    ``D`` and ``M`` value is conjugated and every ``X`` ``phase_rad`` is
    negated, in one place
    (:meth:`~radiosim.io.jones_config.JonesConfig.in_internal_convention`), so
    every solver and every backend sees the same numbers.

When the field is required
~~~~~~~~~~~~~~~~~~~~~~~~~~

The field has **no default**. It is required exactly when a block carries a
value whose meaning the convention changes, and it is **rejected** when no block
does, because a setting that cannot change the run would be a configuration
surface with nothing behind it. Both rejections happen at configuration
validation, before anything is resolved, and name the terms involved.

.. list-table::
   :header-rows: 1
   :widths: 10 50 40

   * - Term
     - Makes the field required
     - Never makes it required
   * - ``G``
     - a non-zero ``phase_error_rad``, array-wide or in an override
     - ``amplitude_error``, ``elevation_curve``, every ``time_model`` (the
       sinusoidal ``phase_rad`` is the phase of a real modulation)
   * - ``B``
     - a polynomial coefficient or tabulated gain with a non-zero imaginary
       part
     - real coefficients and gains
   * - ``X``
     - a non-zero ``phase_rad``
     - ``delay_s`` (see below)
   * - ``D``
     - an ``explicit`` value or ``frequency_polynomial`` coefficient with a
       non-zero imaginary part; an ``ixr`` model with a non-zero ``phase_rad``
     - real leakages; ``ixr`` with zero phase
   * - ``M``
     - a matrix entry with a non-zero imaginary part
     - real entries

The rule reads the values as written, array-wide defaults and overrides alike;
it does not ask whether an override hides a default from every antenna, because
configuration validation does not know the instrument. A phase written as
``0`` or ``-0.0`` and an imaginary part written as ``0`` or ``-0.0`` are real.
No governed term draws values from a random distribution or reads them from a
file, so the written values are the whole input. A run whose ``G``, ``B``,
``X``, ``D`` and ``M`` values are all real runs exactly as it did before the
field existed, needs no field, and keeps its ``jones_sha256``.

What the field does not cover
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Delays in seconds (``Kd.delay_s``, ``X.delay_s``, ``Rc.cable_delay_s``), the
reference frequencies of ``Kd`` and ``X`` and every ``Rc``, ``P``, ``T``, ``Z``
and ``Q`` value are read in the internal convention under either setting. In
particular ``value_convention: pyuvdata`` negates an ``X`` ``phase_rad`` — the
in-band phase at ``reference_frequency_hz`` — but not its ``delay_s`` or its
reference, so it is not the plain conjugate of an ``X`` that has a delay. Users bringing values from hera_sim
must convert the uncovered ones themselves; measured against hera_sim 4.3.1
(``sigchain.Bandpass`` and ``sigchain.Reflections`` applied to RadioSim's own
UVFITS read by pyuvdata 3.2.4; 4 antennas, 4 channels at 100–130 MHz, 3 times;
largest absolute difference relative to the largest reference amplitude):

* ``Kd``: hera_sim's delay is referenced to zero frequency, so it is the same
  number as ``Kd.delay_s`` with ``reference_frequency_hz: 0``
  (:math:`9.8\times10^{-16}`; the negated delay is off by 1.92). This was
  measured before ``Kd`` had a reference; the zero-reference cube is
  bit-identical to the one measured.
* ``Rc``: hera_sim's reflection phase is ``-phase_rad`` with the same amplitude
  and delay (:math:`8.3\times10^{-16}`; the unnegated phase is off by 0.099).

Where the record is
~~~~~~~~~~~~~~~~~~~

The term snapshots keep the values **as typed**. Each ``G``, ``B``, ``X``,
``D`` or ``M`` snapshot whose block carries a complex value also holds
``value_convention``, so the setting enters ``jones_sha256`` and through it
``scientific_sha256``: one document run under the two settings gives two
different fingerprints, as it gives two different cubes. The HDF5 ``jones/``
group carries the snapshots, and the summary's ``jones`` block reports
``value_convention`` (``null`` when no complex value was configured).
``ResolvedJonesTerms.value_convention`` returns it in code.

What ``casa_disk`` promises, term by term
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``casa_disk`` means "used as typed, in the convention CASA reads from
RadioSim's files". Whether a CASA calibration table then reproduces the typed
values depends on how CASA parameterizes each term, and for ``X`` and ``Kd`` it
does not do so unchanged. Measured with CASA 6.7.6 (``applycal`` and
``calibrater.corrupt``) on RadioSim's own Measurement Sets: 4 alt-az antennas
with ``P``, 4 polarized point sources, 3 times 300 s apart, 4 channels at
100–130 MHz, cross-correlations, the ``double`` preset (then named
``standard``). The metric is the
largest absolute difference between CASA's corrected data and the uncorrupted
run, relative to the largest uncorrupted amplitude; the ``DATA`` column is
``complex64``, so a few times :math:`10^{-7}` is the floor. Calibration tables
were written with ``calibrater.createcaltable`` and filled with the table tool,
not solved.

.. list-table::
   :header-rows: 1
   :widths: 12 50 18 20

   * - Term
     - CASA table that reproduces the typed values
     - Residual
     - Wrong mapping
   * - ``G``
     - ``G Jones`` ``CPARAM`` :math:`=(1+a)e^{+i\phi}`, unchanged
     - 2.0e-7
     - conjugate: 1.95
   * - ``B``
     - ``B Jones`` ``CPARAM`` :math:`=b(\nu)`, unchanged
     - 3.7e-7
     - conjugate: 0.27
   * - ``D`` alone, or with ``G``
     - ``Dgen``, ``Dfgen`` or ``DfLLS`` ``CPARAM`` :math:`(c_0,c_1)=(d_0,d_1)`,
       unchanged
     - 1.9e-7 (``G`` with ``D``: 2.9e-7)
     - conjugate: 0.145; feed swap: 0.12
   * - ``D`` with CASA ``Df``
     - none: CASA's ``D`` and ``Df`` types (``polcal``'s default family) are a
       linearised leakage, not :math:`[[1,d_0],[d_1,1]]`
     - 1.04e-2 at :math:`\max|d|=0.061`
     -
   * - ``X``, phase common to the array
     - ``Xf`` with :math:`x=e^{-i\phi_x}`, i.e. CASA's phase is ``-phase_rad``
     - 9.6e-8
     - :math:`x=e^{+i\phi_x}`: 0.194
   * - ``X``, a phase per antenna
     - ``Xf`` with :math:`x_p=e^{-i\phi_{x,p}}` **and** a ``G`` table phase
       :math:`e^{+i\phi_{x,p}}` on both feeds of antenna :math:`p`
     - 1.8e-7
     - ``Xf`` alone: 0.71
   * - ``X`` with a delay, common, ``reference_frequency_hz`` :math:`=\nu_r`
     - ``Kcross`` with delay :math:`-\tau_x` on feed 0 and 0 on feed 1, plus
       ``Xf`` :math:`x=e^{-i\phi_x}`
     - 1.7e-7
     - :math:`+\tau_x`: 0.090; the same tables on a run referenced to 0:
       0.27
   * - ``X`` with a delay, a phase and delay per antenna,
       ``reference_frequency_hz`` :math:`=\nu_r`
     - as above per antenna, plus the scalar
       :math:`e^{+i(\phi_{x,p}+2\pi(\nu-\nu_r)\tau_{x,p})}` on both feeds of
       antenna :math:`p` (a ``B`` table)
     - 2.0e-7
     - the same tables on a run referenced to 0: 1.19
   * - ``D`` and ``X`` together
     - ``Dfgen`` :math:`c_0=d_0e^{-i\phi_x}`, :math:`c_1=d_1e^{+i\phi_x}` with
       ``Xf`` :math:`x=e^{-i\phi_x}`
     - 1.9e-7
     - single-term mappings: 6.3e-2; opposite signs: 0.119
   * - ``Kd``, ``reference_frequency_hz`` :math:`=\nu_K`
     - ``K Jones`` ``FPARAM`` :math:`=-\tau` (in ns)
     - 9.8e-8
     - :math:`+\tau`: 1.35; the same table on a run referenced to 0: 1.94
   * - ``M``
     - no CASA table; the Measurement Set's ``DATA`` carries the typed
       :math:`M_{pq}` entry by entry
     - 7.0e-8
     - conjugate: 0.12

Why ``X``, ``Kd`` and ``D`` with ``X`` need a conversion:

* CASA's one-parameter ``Xf`` is :math:`\mathrm{diag}(x, 1)`, with the phase
  on feed 0, while RadioSim's ``X`` is :math:`\mathrm{diag}(1, e^{i\phi_x}) =
  e^{i\phi_x}\,\mathrm{diag}(e^{-i\phi_x}, 1)`. The scalar cancels only when
  every antenna has the same phase, which is why a per-antenna phase needs the
  compensating ``G`` phase.
* CASA applies ``D`` then ``X`` (:math:`J = D X`; measured on a random model:
  1.2e-7 against 0.29 for :math:`X D`), RadioSim ``X`` then ``D``
  (:math:`J = X D`).
* CASA's ``K`` and ``Kcross`` are
  :math:`e^{+2\pi i\tau(\nu-\nu_r)}`: the opposite delay sign to ``Kd``, and
  referenced to a frequency :math:`\nu_r`, the single channel frequency of the
  table's spectral window (120 MHz for a ``createcaltable`` table of the four
  channels above, 115 MHz, the band centre, for a ``gencal`` ``sbd`` table).
  ``Kd`` and ``X`` take the same reference as ``reference_frequency_hz``; set
  it to the table's :math:`\nu_r` and the delay is the table's with its sign
  reversed, with no extra phase. With any other reference the difference
  :math:`2\pi\tau(\nu_r-\nu_\mathrm{ref})` must be carried by a phase
  table.

Through CASA's ``importuvfits`` of RadioSim's UVFITS file the same mappings give
9.6e-8 to 3.7e-7 for ``G``, ``B``, ``D``, ``X`` and ``Kd``. AIPS and MIRIAD
solutions have not been measured; no mapping is promised for them.

What ``pyuvdata`` promises
~~~~~~~~~~~~~~~~~~~~~~~~~~

The typed values reproduce the same values applied directly to the pyuvdata
``UVData`` object of the uncorrupted run. Measured with the array and band
above, against hera_sim 4.3.1 ``sigchain.apply_gains`` for ``G`` and ``B`` and
against :math:`J_p V J_q^H` (or :math:`M \odot V`) written in NumPy for ``D``,
``X`` (a phase per antenna) and ``M``, on RadioSim's UVFITS files read by
pyuvdata 3.2.4: ``G`` 3.2e-16, ``B`` 3.6e-16, ``D`` 3.7e-16, ``X`` 2.2e-16,
``M`` 1.8e-16. The same typed numbers run as ``casa_disk`` are off by 1.46,
0.27, 0.145, 0.71 and 0.13. ``Kd`` and ``Rc`` are outside the field; see above.


G — complex electronic gain
---------------------------

``G`` is the per-antenna, per-feed complex voltage gain of the receiving chain
downstream of the feed. It is direction-independent, frequency-independent, and
diagonal:

.. math::

   G_p(t) = g_\mathrm{el}(\mathrm{el}_\mathrm{ref})
            \, \mathrm{diag}\bigl(g_{p0}(t),\, g_{p1}(t)\bigr),
   \qquad
   g_{pf}(t) = (1 + a_{pf}) \, e^{i \phi_{pf}} \, s_{pf}(t)

with :math:`a_{pf}` a fractional amplitude error, :math:`\phi_{pf}` a phase
error in radians, and :math:`f \in \{0, 1\}` the feed index **in the antenna's
own receptor basis**. ``G`` sits correlator-side of ``C``, which is why it is
defined per feed index rather than per ``x``/``y``.

*Reference:* Hamaker, Bregman & Sault (1996), A&AS **117**, 137; Smirnov (2011),
A&A **527**, A106, §6. A non-zero phase follows ``jones.value_convention``
(:ref:`jones-value-convention`); under ``casa_disk`` a CASA ``G Jones`` table's
``(1 + a) e^{i phi}`` is written unchanged.

Configuration
~~~~~~~~~~~~~

.. code-block:: yaml

   jones:
     value_convention: casa_disk    # required: the override below has a phase
     G:
       amplitude_error: 0.02          # fractional, array-wide default
       phase_error_rad: 0.0
       per_antenna:                   # optional; overrides the defaults
         - antenna: 12
           feed: 0                    # 0 or 1, in the antenna's own basis
           amplitude_error: 0.05
           phase_error_rad: 0.13
       elevation_curve: [1.0, -1.0e-4]  # optional; polynomial in elevation (deg)
       time_model:                    # optional; default {kind: constant}
         kind: linear_drift           # constant | linear_drift | sinusoidal
         rate_per_hour: 0.01

``per_antenna`` entries are keyed by **antenna number** and validated against
the resolved instrument: an unknown number is rejected, as is a repeated
``(antenna, feed)`` pair or a feed index outside ``{0, 1}``. An explicit entry
beats the array-wide default, and an entry may override only one of the two
values.

Time models
~~~~~~~~~~~

Three closed forms, none of which draws a random number, so two runs of the same
configuration produce the same gains bit for bit. ``t`` is measured in hours
from the **first sample of the observation**.

.. list-table::
   :header-rows: 1
   :widths: 20 50 30

   * - ``kind``
     - :math:`s(t)`
     - Fields
   * - ``constant``
     - :math:`1`
     - none
   * - ``linear_drift``
     - :math:`1 + r\,t`
     - ``rate_per_hour``
   * - ``sinusoidal``
     - :math:`1 + d \sin(2\pi t / P + \varphi)`
     - ``depth``, ``period_hours``, ``phase_rad``

A ``per_antenna`` entry may carry its own ``time_model``, which replaces the
array-wide one for that antenna and feed alone (an entry may set only a
``time_model``). A drifting array model that every feed replaces with
``constant`` drifts nowhere, and such a block is refused as the identity.

.. _jones-seeded-draws:

Seeded random draws
~~~~~~~~~~~~~~~~~~~

``G``, ``B`` and ``Kd`` can draw random errors. Every draw is a pure function of
a stable key, never of a stream position:

* the generator ``radiosim.jones-draws.philox4x32-10.box-muller.v1`` is the
  thermal-noise stage's NumPy Philox4x32-10 with its own key,
  :math:`\mathrm{SHA256}(\texttt{radiosim.jones.draws.v1} \| \mathrm{term} \| 0 \| \mathrm{seed})`,
  so a ``G`` seed and a noise seed of the same value give unrelated numbers;
* one draw's counter is ``(2 * stream + feed, antenna number, index low word,
  index high word)``, and it yields two independent standard normals
  :math:`z_0, z_1` by Box-Muller in float64.

The key holds the antenna **number**, not its row, so antenna :math:`p`'s draw
does not change when another antenna is removed from the run; nothing depends
on the backend, the worker count or the baseline selection. ``seed`` is
required wherever a block draws, with no default, in :math:`[0, 2^{63})`. The
written block (seed included) and the generator name are part of the term
snapshot and so of ``jones_sha256`` and ``scientific_sha256``. Draws are made
in RadioSim's internal value convention under either ``value_convention``; a
symmetric error has the same distribution in both. A block that draws but has
zero variance is refused: it cannot change the run.

Random gain errors: ``scatter``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: yaml

   jones:
     G:
       amplitude_error: 0.0
       scatter:
         seed: 271828
         amplitude_sigma: 0.05     # sd of the fractional amplitude error
         phase_sigma_rad: 0.1      # sd of the phase error

Each antenna and feed gets :math:`a_{pf} \to a_{pf} + \sigma_a z_0` and
:math:`\varphi_{pf} \to \varphi_{pf} + \sigma_\varphi z_1` (stream 0, index 0),
added to the array-wide or overridden value. The draws are static: they do not
change over the run.

Stochastic gain processes: ``fluctuation``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: yaml

   jones:
     G:
       fluctuation:
         kind: ornstein_uhlenbeck   # or squared_exponential
         sampling: exact            # OU only, required: exact or slot_hold
         seed: 31
         correlation_time_hours: 0.25
         amplitude_sigma: 0.02
         phase_sigma_rad: 0.05

The gain is multiplied by
:math:`(1 + \sigma_a u_{a,pf}(t))\,e^{i\sigma_\varphi u_{\varphi,pf}(t)}`, where
:math:`u_a` and :math:`u_\varphi` are independent zero-mean Gaussian
processes of **unit variance** at every time. They are defined on absolute
time: a value depends only on its own time, so a run whose time grid is a
subset of another's gets bit-identical values at the shared samples. Each
starts from white noise on a lattice of step :math:`h = \tau/16` (index
:math:`n`, stream 1), smoothed by a kernel and normalised at each lattice
coordinate:

.. math::

   v(q) = \frac{\sum_n w(q - n)\,\xi_n}{\sqrt{\sum_n w(q - n)^2}}, \qquad
   q = \frac{86400\,\mathrm{MJD}(t)}{h}.

``squared_exponential``
   :math:`u(t) = v(q)` with :math:`w(x) = e^{-(x/16)^2}` for :math:`|x| \le 96`
   (six :math:`\tau` each side). Stationary, with correlation
   :math:`e^{-\Delta t^2 / (2\tau^2)}` at every time and lag; measured
   deviation at most 3.3e-16 (41 phases, lags :math:`\tau/16` to :math:`3\tau`).
   ``sampling`` is refused.
``ornstein_uhlenbeck``
   :math:`w(x) = e^{-x/16}` for :math:`0 \le x \le 640` (40 :math:`\tau`, one
   sided). At the lattice nodes the values have the OU correlation
   :math:`e^{-|\Delta t|/\tau}` (measured within 3.3e-16). A one-sided
   exponential kernel does not move :math:`v` between nodes, so how :math:`u` is
   sampled between them is a required choice, ``sampling``:

   ``slot_hold``
      :math:`u(t) = v(q)`: a **piecewise-constant** process, constant on each
      cell :math:`[kh, (k+1)h)` of absolute time counted from MJD 0 (up to
      float64 rounding, 4.5e-16 relative). It is **not stationary**: the
      correlation at a fixed lag depends on where the samples fall in their
      cells. It is exact between samples on cell boundaries and for lags of
      whole cells; two samples in one cell are perfectly correlated, and the
      worst-case error is :math:`1 - e^{-1/16} = 0.061` (a lag just under
      :math:`h` inside one cell). At :math:`\tau = 15` min a cell is 56.25 s, so
      a 10 s cadence sees the same gain on five or six consecutive integrations
      and then a jump.
   ``exact``
      A stationary OU process, exact at every sample time. The node values are
      :math:`v(k)`. Between nodes :math:`u` is the OU bridge, refined
      dyadically: given values :math:`x`, :math:`y` at the ends of an interval
      of half-width :math:`d`, the midpoint is Gaussian with mean
      :math:`r(x+y)/(1+r^2)` and variance :math:`(1-r^2)/(1+r^2)`,
      :math:`r = e^{-d/\tau}`. A float64 :math:`q` has a finite binary
      fraction, so the refinement ends exactly on :math:`q` after one level per
      fraction bit (about 20 to 40 near MJD 60000). The draw at level
      :math:`l` and midpoint numerator :math:`m` (the midpoint times
      :math:`2^l`) has index :math:`l \cdot 2^{56} + m`. Every value depends
      only on its own time, so the time-subset identity holds, and the joint
      distribution of any set of samples is the OU one: measured from the exact
      linear forms of the construction, the correlation is within 1.0e-15 of
      :math:`e^{-|\Delta t|/\tau}` (21 phases, 1025 lags in
      :math:`[0, 4\tau]`). At nodes it equals ``slot_hold``. It costs about
      three times ``slot_hold``: measured on an M1 Max with 50 antennas, 200
      samples at a 10 s cadence and :math:`\tau = 900` s, 0.53 ms per sample
      against 0.17 ms.

The absolute time enters at the resolution of a float64 MJD, about one
microsecond. The cost is one Philox draw per antenna, feed and lattice point
spanning the run plus the kernel support.

Gains from a file: ``table``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A table multiplies the rest of ``G`` by :math:`T_{pf}(t, \nu)`. With a
frequency axis, ``G`` is frequency dependent.

.. code-block:: yaml

   jones:
     G:
       table:
         format: csv
         path: gains.csv              # relative to the document
         unused_antennas: refuse      # required: ignore or refuse
         value_convention: casa_disk  # required for csv
         time_interpolation: linear   # required when the file has time nodes
         frequency_interpolation: exact
         complex_interpolation: real_imaginary  # required when an axis is linear

``csv``
   Header exactly
   ``antenna_number,feed,time_mjd,frequency_hz,gain_real,gain_imag``. As in the
   thermal-noise receiver tables, ``*`` in ``antenna_number`` is the default for
   every antenna the file does not list, ``*`` in ``time_mjd`` or
   ``frequency_hz`` is one value for every time or channel, and ``#`` and blank
   lines are skipped. ``*`` in ``feed`` writes both feeds. The rows of one
   antenna and feed form a full grid of its times by its frequencies, and an
   axis is either ``*`` or explicit nodes, never both.
``unused_antennas``
   Required for both formats, no default: an antenna the file lists but the
   run does not use is either ignored (``ignore``: a whole-array calibration
   table driving a subset run) or refused (``refuse``: the noise receiver
   tables' rule, so a table written for another array is not applied by
   accident). A ``*`` row is a default, never an unused antenna.
``uvcal``
   Anything ``pyuvdata.UVCal.read`` opens (calh5, calfits), ``cal_type: gain``,
   not wide-band, with no flagged value for an antenna and feed the run uses.
   ``feed_jones`` is required: the ``jones_array`` code for feed 0 and the one
   for feed 1 (``[-5, -6]`` for ``xx``, ``yy``). ``value_convention`` is refused:
   the values are pyuvdata's and are conjugated into the internal convention. A
   ``divide`` gain convention is inverted. Times are ``JD - 2400000.5``.
   pyuvdata 3.2.1 stores solution times as ``time_array`` or ``time_range``,
   never both. ``time_array`` times are explicit nodes. One solution given by
   ``time_range`` is constant in time (no ``time_interpolation``) and must
   cover every run time, ends included to ``1e-9`` day (the JD round trip
   moves a time by up to 2.3e-10 day); a run time outside it is refused. More
   than one ``time_range`` solution is refused.

Interpolation is a required choice per axis, needed exactly when some antenna
has explicit nodes on it (even a single node) and refused otherwise. ``exact`` needs each run sample
to equal a node (frequencies to a relative ``1e-12``, times to ``1e-9`` day,
the one tolerance of every time comparison with a table).
``linear`` interpolates between the two neighbouring nodes, frequency first
and then time; ``real_imaginary`` interpolates the two parts and
``amplitude_phase`` the modulus, with the phase along the shorter arc. A sample
outside the nodes is refused: a table is never extrapolated. Every antenna and
feed of the run needs a row of its own or a ``*`` default. The term snapshot
records the SHA-256 of the file's bytes in place of the path, so the
fingerprint follows the content and not the location; the path is in the
configuration provenance. A table whose every value the run uses is exactly
1 is refused, whatever else the ``G`` block holds: like a zero-variance draw,
it cannot change ``G``.

The elevation gain curve
~~~~~~~~~~~~~~~~~~~~~~~~

``elevation_curve`` gives the coefficients :math:`c_k` of
:math:`g_\mathrm{el}(\mathrm{el}) = \sum_k c_k \, \mathrm{el}^k`, with the
elevation in **degrees**, lowest order first. The elevation is that of the
*pointing centre*, which is a direction-independent quantity — enabling the
curve does not make ``G`` direction-dependent.

.. warning::

   RadioSim's pointing centre is the fixed zenith (a tracked
   ``visibility.phase_center`` moves the correlator phase, not the beam), so the
   pointing elevation is exactly 90 degrees at every time sample and the curve
   evaluates to a single constant for the whole run. It is a real, non-identity
   gain — it multiplies each antenna's voltage by :math:`g_\mathrm{el}(90)`, so
   every visibility by :math:`g_\mathrm{el}(90)^2` — but it does not vary, and it
   will not until RadioSim models a pointing that tracks. If you want a gain that
   changes over the observation today, use ``time_model``.

What ``G`` does and does not do
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``G`` is diagonal, always.
* ``G`` is **not** unitary unless every amplitude error is zero, the time model
  is constant, and there is no elevation curve. A gain that attenuates cannot
  preserve power. With a ``fluctuation`` or a ``table`` it reports itself as
  not unitary.
* ``G`` is frequency independent unless a ``table`` has a frequency axis.
* A common real amplitude error :math:`a` on both feeds of both antennas scales
  every correlation of a baseline by exactly :math:`(1+a)^2`.
* The elevation gain :math:`g_\mathrm{el}` is a voltage factor like
  :math:`1+a`: it scales every visibility by :math:`g_\mathrm{el}^2`
  (``elevation_curve: [1.1]`` scales the cube by 1.21).
* Every real amplitude factor must stay positive: ``amplitude_error`` must
  exceed ``-1``, and a scatter draw, the elevation gain, a time model anywhere
  between the first and last sample, or a fluctuation sample at or below zero
  is refused. A negative amplitude is a phase of :math:`\pi` and belongs in
  ``phase_error_rad``; a zero is a dead antenna.
* A pure phase error leaves all four correlation amplitudes unchanged and
  changes only phases; a phase common to the whole array cancels entirely.
* Antenna-based gains leave the **parallel-hand closure phase** invariant when
  every antenna's receptors are in the output basis (all linear reported as
  ``linear_xy``, or all circular as ``circular_rl``). That is what
  distinguishes a Jones term from a baseline-dependent error. It does not hold
  on a mixed array: ``G`` is diagonal in each antenna's own basis, and an
  antenna converted to another output basis mixes its two gains into both
  hands. Measured on a three-antenna triangle with per-feed phase errors: all
  linear, the ``XX`` and ``YY`` closure phases move by at most 1.4e-16 rad;
  with antenna 0 circular and the output linear, by 1.0e-3 rad. A cross-hand
  closure phase is not invariant on any array (0.97 rad on the all-linear
  triangle), because each hand carries a different feed's gain.
* ``G`` commutes with ``B``.


B — bandpass
------------

``B`` is the per-antenna, per-feed complex frequency response of the signal
chain. It is the frequency-dependent counterpart of ``G``: the same diagonal
matrix, with structure across the band rather than across time.

.. math::

   B_p(\nu) = \mathrm{diag}\bigl(b_{p0}(\nu),\, b_{p1}(\nu)\bigr)

*Reference:* Smirnov (2011), A&A **527**, A106, §6. Complex values follow
``jones.value_convention`` (:ref:`jones-value-convention`); under
``casa_disk`` a CASA ``B Jones`` table's values are written unchanged.

Configuration
~~~~~~~~~~~~~

.. code-block:: yaml

   jones:
     B:
       model:
         kind: polynomial               # polynomial | tabulated
         coefficients: [1.0, 0.0, -0.05]
         reference_frequency_hz: null   # null = band centre
         scale_frequency_hz: null       # null = half-bandwidth
       per_antenna: []                  # same (antenna, feed) keying as G

A per-antenna override replaces that feed's whole ``model``.

``polynomial``
~~~~~~~~~~~~~~

.. math::

   b(\nu) = \sum_k c_k x^k,
   \qquad
   x = \frac{\nu - \nu_\mathrm{ref}}{\nu_\mathrm{scale}}

``reference_frequency_hz`` defaults to the midpoint of the first and last
channel **centres**, and ``scale_frequency_hz`` to half their difference, so
:math:`x` runs from exactly :math:`-1` at the first channel centre to
:math:`+1` at the last (not at the band edges, which lie half a channel width
further out) and a low-order polynomial
stays well conditioned wherever in the spectrum the band sits. Coefficients may
be complex.

A single-channel observation has no half-bandwidth. Rather than substitute some
other number — which would make the same configuration mean different things at
different band widths — resolution rejects it and asks for
``scale_frequency_hz`` explicitly.

``tabulated``
~~~~~~~~~~~~~

.. code-block:: yaml

   jones:
     value_convention: casa_disk      # required: two gains are complex
     B:
       model:
         kind: tabulated
         node_frequencies_hz: [9.0e+7, 1.0e+8, 1.1e+8, 1.2e+8]
         gains: [[0.9, 0.0], [1.0, 0.05], [0.98, -0.02], [0.9, 0.0]]

Complex gains at explicit node frequencies, interpolated by cubic spline in the
real and imaginary parts separately, with SciPy's ``CubicSpline`` default
**not-a-knot** end condition (the third derivative is continuous at the
second and second-to-last nodes; checked: equal to
``CubicSpline(..., bc_type="not-a-knot")`` exactly, and 0.021 away from the
natural spline on a five-node example). At least four strictly increasing nodes
are required, and one gain per node.

Frequencies outside the node range are **rejected, not extrapolated**. A
bandpass continued past its own measurement is a fabricated number, and
RadioSim will not fabricate one silently — if the nodes do not span every
observed channel, the run stops and says so.

Random shape errors: ``scatter``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: yaml

   jones:
     B:
       model: {kind: polynomial, coefficients: [1.0, 0.0, -0.05]}
       scatter:
         seed: 77
         draw: complex              # or real; required
         coefficient_sigmas: [0.02, 0.01, 0.005]
         reference_frequency_hz: 1.5e8
         scale_frequency_hz: 2.5e7

Every feed's response, polynomial or tabulated, is multiplied by
:math:`1 + \sum_k c_{k,pf}\,x^k` with
:math:`x = (\nu - \nu_\mathrm{ref})/\nu_\mathrm{scale}`. For ``complex``,
:math:`c_k = \sigma_k (z_0 + i z_1)/\sqrt{2}`, a circular complex normal with
:math:`E|c_k|^2 = \sigma_k^2`; for ``real``, :math:`c_k = \sigma_k z_0`
(stream 0, index :math:`k`; see :ref:`jones-seeded-draws`). The
perturbation's reference and scale frequencies are required rather than
derived from the band, so a channel subset sees the same shape. At least one
:math:`\sigma_k` must be positive. The draws do not vary in time.

What ``B`` does and does not do
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``B`` is diagonal, always, and frequency-dependent by definition.
* ``B`` is not unitary for any realistic configuration: a bandpass is an
  attenuation profile.
* A real bandpass :math:`b(\nu)` on both antennas takes :math:`V(\nu)` to
  :math:`b(\nu)^2 V(\nu)`, independently at each channel.
* A real, frequency-flat bandpass is exactly a ``G`` amplitude error. The two
  stay separate terms because one is *defined* to carry frequency structure and
  the other is not.


Rc — cable reflection
---------------------

``Rc`` is the standing-wave ripple a reflection in an antenna's RF cable puts
across the band. It is direction-independent, frequency-dependent, diagonal, and
**not** unitary:

.. math::

   Rc_p(\nu) = \mathrm{diag}\bigl(r_{p0}(\nu),\, r_{p1}(\nu)\bigr),
   \qquad
   r_{pf}(\nu) = 1 + A_{pf}\,
        e^{-2\pi i \nu \tau_{\mathrm{cable},pf} + i\phi_{pf}}

:math:`A` is a dimensionless reflection amplitude, :math:`\tau_\mathrm{cable}`
the **round-trip** cable delay in seconds, and :math:`\phi` a phase offset. This
is the first-order, single-bounce reflection; multiple bounces would add terms in
:math:`A^2 e^{-4\pi i\nu\tau_c}` and are out of scope.

*Reference:* Kern et al. (2020), ApJ **888**, 70; Beardsley et al. (2016),
ApJ **833**, 102; Ewall-Wice et al. (2016), MNRAS **460**, 4320.

Configuration
~~~~~~~~~~~~~

.. code-block:: yaml

   jones:
     Rc:
       amplitude: 0.01          # dimensionless; 0 < |A| < 1
       cable_delay_s: 1.5e-7    # round-trip, seconds
       phase_rad: 0.0
       per_antenna:             # same (antenna, feed) keying as G
         - antenna: 3
           feed: 1
           amplitude: 0.04

An amplitude outside :math:`0 < |A| < 1` is **rejected** — a reflection cannot
return more power than it receives, and a zero one is not a reflection. The
rejection names the physics rather than reporting a bounds error, and it applies
to a per-antenna override as well as to the array-wide default.

What ``Rc`` does and does not do
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* :math:`|r|` oscillates between :math:`1 - A` and :math:`1 + A` with frequency
  period :math:`1/\tau_\mathrm{cable}`.
* The delay-domain (frequency-Fourier) transform of a corrupted spectrum carries
  a secondary peak at **exactly** :math:`\tau_\mathrm{cable}` with relative
  amplitude :math:`A`. That peak is why ``Rc`` is a term of its own rather than a
  bandpass shape: a smooth bandpass is compact around zero delay, and a
  reflection is not.
* With one cable on both feeds of both antennas, every correlation is scaled by
  the real factor :math:`|r(\nu)|^2` and no phase moves — the exact opposite of
  ``Kd``'s common-mode behaviour.
* A reflection with ``cable_delay_s: 0.0`` is legal and is a constant complex
  offset rather than a ripple. It is reported as frequency-**independent**,
  because it is.


Kd — instrumental delay
-----------------------

``Kd`` is a per-antenna, per-feed delay offset in the signal chain. It is
direction-independent, frequency-dependent, diagonal, and unitary:

.. math::

   Kd_p(\nu) = \mathrm{diag}\bigl(e^{-2\pi i (\nu-\nu_\mathrm{ref}) \tau_{p0}},\,
                                  e^{-2\pi i (\nu-\nu_\mathrm{ref}) \tau_{p1}}\bigr)

:math:`\nu_\mathrm{ref}` is ``reference_frequency_hz``, **required** with no
default: the frequency at which every delay adds no phase, as a CASA ``K``
solution has one. ``0`` references the delay to zero frequency, which is what
every release before the field did, and reproduces those results bit for bit.
The **negative** exponent is RadioSim's one delay-sign convention, the same one
the geometric phase :math:`e^{-2\pi i\, \vec b \cdot \vec s}` uses: a positive
delay produces :math:`e^{-i\,\text{positive}}` everywhere.

*Reference:* Thompson, Moran & Swenson (2017), 3rd ed., Chapter 7. CASA's
``K Jones`` has the opposite delay sign: with ``reference_frequency_hz`` equal
to a CASA ``K`` table's reference frequency, the table's delay is ``-delay_s``
and nothing else is needed (measured, :ref:`jones-value-convention`).
``delay_s`` and ``reference_frequency_hz`` are read the same way under either
``jones.value_convention``.

Configuration
~~~~~~~~~~~~~

.. code-block:: yaml

   jones:
     Kd:
       delay_s: 1.0e-9          # array-wide default, per feed
       reference_frequency_hz: 1.15e+8  # required; 0.0 = zero frequency
       per_antenna:             # same (antenna, feed) keying as G
         - antenna: 7
           feed: 0
           delay_s: 4.5e-9

``delay_s`` defaults to zero, so a block written with ``per_antenna`` alone means
"these feeds only". A block that resolves to zero everywhere is rejected as the
identity.

Random delays: ``scatter``
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: yaml

   jones:
     Kd:
       reference_frequency_hz: 1.5e8
       scatter: {seed: 5, delay_sigma_s: 2.0e-9}

Every feed gets :math:`\tau_{pf} \to \tau_{pf} + \sigma_\tau z_0` (stream 0,
index 0; see :ref:`jones-seeded-draws`), on top of the array-wide or
overridden delay. ``delay_sigma_s`` must be positive. The draws are static.

What ``Kd`` does and does not do
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* A delay **common to both feeds of every antenna** cancels exactly on every
  cross-correlation: the term enters as :math:`e^{-2\pi i(\nu-\nu_\mathrm{ref})\tau_p}`
  on antenna :math:`p` and as its conjugate on antenna :math:`q`, leaving
  :math:`e^{-2\pi i(\nu-\nu_\mathrm{ref})(\tau_p - \tau_q)} = 1`. If you want a whole-array delay to
  do something, it has to be *differential*.
* A differential delay is a pure baseline phase slope: every correlation
  amplitude is unchanged and the phase is exactly linear in frequency.
* ``Kd`` is antenna-based, so it leaves the **parallel-hand closure phase**
  invariant when every antenna's receptors are in the output basis, as for
  ``G`` (measured with per-feed delays: at most 1.1e-16 rad all linear, 4.3e-3
  rad with antenna 0 circular and the output linear). A fringe slope looks like
  a baseline property and is not one.
* A delay shared by an antenna's two feeds is a *scalar* phase on that antenna,
  and RadioSim reports it as such.


X — cross-hand phase and delay
------------------------------

``X`` is the relative phase between an antenna's two feed paths, constant in
frequency or linear in it. It is direction-independent, diagonal, and unitary:

.. math::

   X_p(\nu) = \mathrm{diag}\bigl(1,\;
              e^{\,i(\phi_x + 2\pi(\nu-\nu_\mathrm{ref})\tau_x)}\bigr)

:math:`\nu_\mathrm{ref}` is ``reference_frequency_hz``, **required** with no
default whenever ``X`` is configured — also when no delay is set — as a CASA
``KCROSS`` solution has one: :math:`\phi_x` is the in-band phase at
:math:`\nu_\mathrm{ref}`. ``0`` references the delay to zero frequency, as
every release before the field did, and reproduces those results bit for bit.

Cross-hand phase and cross-hand delay are the same matrix — one
frequency-constant term and one frequency-linear one — so they are one term with
two parameters rather than two terms.

The first entry is exactly :math:`1`, not a second free parameter. Only the
*relative* phase between the two feeds is physical: any pair of feed phases
factorizes into a common phase, which ``G`` owns and which cancels on every
baseline, times a relative phase, which is this term. A second parameter here
would be exactly degenerate with ``G``.

*Reference:* Sault, Hamaker & Bregman (1996), A&AS **117**, 149; Smirnov
(2011), §6. ``phase_rad`` follows ``jones.value_convention``; ``delay_s`` and
``reference_frequency_hz`` are read the same way under either setting. This is
**not** CASA's layout: CASA's ``Xf`` and ``Kcross`` act on feed 0, so with
``reference_frequency_hz`` equal to the ``Kcross`` table's reference a CASA
phase :math:`\theta` and delay :math:`\tau_c` common to the array are
``phase_rad = -theta`` and ``delay_s = -tau_c``, a per-antenna phase or delay
needs a compensating phase table, and CASA applies ``D`` before ``X`` — see the
measured mappings in :ref:`jones-value-convention`.

Configuration
~~~~~~~~~~~~~

.. code-block:: yaml

   jones:
     value_convention: casa_disk    # required: phase_rad is not zero
     X:
       phase_rad: 0.1
       delay_s: 0.0
       reference_frequency_hz: 1.15e+8  # required; 0.0 = zero frequency
       per_antenna:             # keyed by antenna number ALONE
         - antenna: 3
           phase_rad: -0.4

``X`` is the one term whose ``per_antenna`` entries carry **no** ``feed`` key.
The parameter is the phase *between* the two feeds, so there is one number per
antenna and a feed index would have to name the feed the phase is not on. A
repeated antenna is rejected, as is an antenna the instrument does not have.

What ``X`` does and does not do
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* With native linear receptors reported in matching ``linear_xy`` output
  (:math:`H=I_2`), a cross-hand phase :math:`\phi_x` leaves both parallel hands
  untouched and multiplies :math:`V_{XY}` by :math:`e^{-i\phi_x}` and
  :math:`V_{YX}` by :math:`e^{+i\phi_x}` — that is, it rotates Stokes :math:`U`
  into Stokes :math:`V` by exactly :math:`\phi_x`, the classic X-Y phase
  signature.
* Unlike a ``G`` phase, a cross-hand phase common to the whole array does **not**
  cancel: it is a phase on one feed only, so it survives on the cross hands.
* ``X`` is defined per feed *index* in the antenna's own basis. On a circular
  receptor the phased native feed is ``L``; the directly affected reported
  correlations are :math:`(RL, LR)` when output is matching ``circular_rl``.
  Cross-basis output retains the exact subsequent ``H`` transform instead of
  preserving those labels element by element.
* ``X`` commutes with ``G``, ``B``, ``Kd`` and ``Rc``, all of which are diagonal
  in the same basis. It does **not** commute with ``D``.


D — polarization leakage
------------------------

``D`` is the first-order cross-coupling between an antenna's two feed chains. It
is direction-independent, optionally frequency-dependent, **non-diagonal** and
**non-unitary**:

.. math::

   D_p(\nu) = \begin{bmatrix}
       1 & d_{p0}(\nu) \\
       d_{p1}(\nu) & 1
   \end{bmatrix},
   \qquad
   v_0 = e_0 + d_{p0}\, e_1, \quad v_1 = e_1 + d_{p1}\, e_0 .

:math:`d_{p0}` is the leakage of feed 1's signal into feed 0's chain and
:math:`d_{p1}` the converse. Both are dimensionless and complex;
:math:`|d| \sim 0.01`–:math:`0.05` is typical of a well built receiver.

**Convention.** This is the D-term form of Conway & Kronberg (1969) and
Thompson, Moran & Swenson (2017, Chapter 4), with ``d0`` on feed 0 and ``d1`` on
feed 1 in the antenna's native feed order (X = feed 0 = East for a native linear
antenna; R = feed 0 for a native circular one). Complex values follow
``jones.value_convention`` (:ref:`jones-value-convention`). Under
``casa_disk``, the two parameters of a CASA ``Dgen``, ``Dfgen`` or ``DfLLS``
table are written here unchanged when ``D`` is enabled alone or with ``G`` —
measured through RadioSim's Measurement Set at 1.9e-7, against 0.145 for their
conjugates. Three cases are not "unchanged": CASA's ``polcal`` default types
``D`` and ``Df`` are a *linearised* leakage that differs from this matrix by
1.04e-2 at :math:`|d| = 0.06`; with ``X`` also enabled, CASA's ``D``-then-``X``
order needs :math:`c_0 = d_0 e^{-i\phi_x}`, :math:`c_1 = d_1 e^{+i\phi_x}`
(6.3e-2 if the single-term values are used); and AIPS and MIRIAD solutions
have not been measured.

*Reference:* Conway & Kronberg (1969), MNRAS **142**, 11; Thompson, Moran &
Swenson (2017), *Interferometry and Synthesis in Radio Astronomy*, 3rd ed.,
Chapter 4; Hamaker, Bregman & Sault (1996), A&AS **117**, 137; Sault, Hamaker &
Bregman (1996), A&AS **117**, 149; Smirnov (2011), §6.4; CASA ``D`` Jones;
Carozzi & Woan (2011), IEEE TAP **59**, 2058 (IXR).

Configuration
~~~~~~~~~~~~~

.. code-block:: yaml

   jones:
     value_convention: casa_disk  # required: d1 is complex
     D:
       d_terms:                 # the array-wide model, naming BOTH feeds
         kind: explicit         # explicit | ixr | frequency_polynomial
         d0: [0.02, 0.0]        # [re, im]
         d1: [0.0, 0.02]
       per_antenna:
         - antenna: 3
           feed: 1
           d_term:              # a per-antenna override names ONE feed
             kind: explicit
             d: [0.0, 0.03]

The array-wide field is ``d_terms`` and the override field is ``d_term``. The
names differ by one letter because the shapes do: the array-wide block names both
feeds, while an override is keyed by a feed index and therefore names one. An
override that had to restate both feeds would make the index it is keyed by
meaningless.

The three kinds
~~~~~~~~~~~~~~~

``explicit``
    Complex ``d0`` and ``d1``, each written ``[re, im]`` or as a bare real
    number. Both default to zero, so a block may name one feed only. This is
    the kind to use for leakages exported from a CASA ``Dgen``, ``Dfgen`` or
    ``DfLLS`` table (see the convention above).

``ixr``
    An intrinsic cross-polarization ratio in decibels, realized as the
    Hermitian leakage

    .. math::

       D = \begin{bmatrix} 1 & d \\ d^{*} & 1 \end{bmatrix},
       \qquad
       d = |d|\, e^{i\phi},
       \qquad
       |d| = \frac{1}{\sqrt{\mathrm{IXR}_\mathrm{lin}}},
       \qquad
       \mathrm{IXR}_\mathrm{lin} = 10^{\mathrm{IXR}_\mathrm{dB}/10},

    i.e. ``d0`` :math:`= d` and ``d1`` :math:`= d^{*}`, with :math:`\phi` the
    ``phase_rad`` field. Carozzi & Woan (2011) define the IXR of a Jones matrix
    from its singular values :math:`\sigma_{\max} \ge \sigma_{\min}`: with
    :math:`\kappa = \sigma_{\max}/\sigma_{\min}`,
    :math:`\mathrm{IXR} = \bigl((\kappa + 1)/(\kappa - 1)\bigr)^2`. The
    Hermitian ``D`` has singular values :math:`1 \pm |d|`, so its realized IXR
    is exactly :math:`1/|d|^2 = \mathrm{IXR}_\mathrm{lin}` for every
    :math:`\phi`; :math:`\mathrm{IXR}_\mathrm{dB} = -20\log_{10}|d|`. A *larger*
    IXR is a *smaller* leakage: 20 dB is :math:`|d| = 0.1`, 30 dB about
    :math:`0.032`. ``ixr_db`` must be positive — :math:`0` dB
    (:math:`|d| = 1`) makes ``D`` singular, a receptor that measures no
    polarization, and no matrix has an IXR below :math:`0` dB.

    The phase does not change the IXR; it chooses which combination of the two
    feeds leaks. A *scaled unitary* matrix such as
    :math:`\bigl[\begin{smallmatrix}1 & d\\ -d^{*} & 1\end{smallmatrix}\bigr]`
    is **not** a leakage of any finite IXR: it rotates :math:`(Q, U, V)` and
    moves no power from Stokes I into the cross hands.

    The IXR belongs to the antenna's whole ``D``, not to one feed. A
    ``per_antenna`` ``ixr`` override gives feed 0 :math:`|d| e^{i\phi}` and feed
    1 :math:`|d| e^{-i\phi}`, exactly as the array-wide block would, and an
    antenna whose two feeds do not come from the same ``ixr_db`` and
    ``phase_rad`` is rejected during setup — it could not realize the configured
    value. Override both feeds of the antenna with one ``ixr`` block, or use
    ``explicit`` for arbitrary per-feed values.

``frequency_polynomial``
    :math:`d(\nu) = \sum_k c_k x^k` with
    :math:`x = (\nu - \nu_\mathrm{ref})/\nu_\mathrm{scale}`, written as
    ``coefficients0`` and ``coefficients1``. ``reference_frequency_hz`` and
    ``scale_frequency_hz`` default to the midpoint of the first and last channel
    centres and half their difference, exactly as for ``B``.

What ``D`` does and does not do
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* :math:`D(0) = I_2` exactly, which is why a zero-leakage block is rejected.
* :math:`\det D = 1 - d_{p0} d_{p1}`, so ``D`` is invertible for every
  physical leakage (:math:`|d| < 1`) — it is a calibratable corruption, not a
  loss of information.
* ``D`` is **not** unitary for any non-zero leakage. A receptor that moves power
  between its two chains while preserving :math:`J J^{H} = I` would be a
  rotation, not a leakage.
* For the matched scalar-beam oracle, homogeneous default-linear receptors use
  :math:`C=P` on both antennas and matching ``linear_xy`` output makes
  :math:`H=I_2`. An **unpolarized** source then has a leakage-free cell
  :math:`c I_2`. The reported corrupted cell is exactly

  .. math::

     V_{01} = c\,\bigl(d_{p0} + d_{q1}^{*}\bigr), \qquad
     V_{10} = c\,\bigl(d_{p1} + d_{q0}^{*}\bigr), \qquad
     V_{00} = c\,\bigl(1 + d_{p0} d_{q0}^{*}\bigr), \qquad
     V_{11} = c\,\bigl(1 + d_{p1} d_{q1}^{*}\bigr),

  with :math:`c=I/2` in the normalized unit-response case — the classic
  instrumental-polarization response (Thompson, Moran & Swenson 2017,
  Chapter 4), here exact rather than first order. For an ``ixr`` array (every
  antenna the same Hermitian ``D``) it becomes
  :math:`V_{01}/V_{00} = 2d/(1 + |d|^2)`, so
  :math:`|V_{01}/V_{00}| = 2\sqrt{\mathrm{IXR}}/(1 + \mathrm{IXR})`, about
  0.198 at 20 dB. This is the sharpest available check that a leakage model
  is right, and RadioSim's test suite reads :math:`c` from the leakage-free run
  and asserts the relation at machine precision. For cross-basis reporting,
  ``H`` acts after ``D`` and the output matrix must instead retain that exact
  basis transform.
* ``D`` does **not** commute with a feed-asymmetric ``G``, ``B``, ``Kd`` or
  ``Rc``, nor with ``X``. The canonical chain puts all of those nearer the
  correlator than ``D``, and that order is observable.
* ``D`` is direction-independent by construction. A leakage that varied across
  the beam is *beam squint*, which belongs to the beam subsystem; modelling it
  here would create a second beam pathway.


P — receptor frame
------------------

A scalar beam :math:`E = e\,I_2` says how strongly an antenna responds in each
direction but not which way its two receptors point there. ``P`` supplies that,
as one real rotation per antenna and direction from the celestial
:math:`(\hat N, \hat E)` pair the coherency is stated in:

.. math::

   P_p(s, t) = R\bigl(\beta_p(s, t)\bigr),
   \qquad
   R(a) = \begin{bmatrix} \cos a & \sin a \\ -\sin a & \cos a \end{bmatrix},

the same :math:`R` the receptor term uses, so
:math:`C_p P_p = M(\mathrm{basis})\,R(\chi_p + \beta_p)`. The angle comes from
the one array-wide setting ``receptors.frame`` (owner decisions D01 and D02).
It has **no default**:

``celestial``
   :math:`\beta = 0`: the receptors follow celestial North and East at every
   direction (``X`` is celestial East). RadioSim's behaviour for fixed and
   unspecified mounts before the setting existed. On an ``alt-az`` mount it
   describes an equatorial mount, not a parked dish. Singular at the celestial
   pole. ``P`` is not built.
``az_za``
   :math:`\beta = \psi(s) + \nu_p\,\mathrm{el}(s)`, with the parallactic angle

   .. math::

      \psi(H, \delta, \phi) = \operatorname{atan2}\bigl(
          \sin H \cos\phi,\;
          \sin\phi \cos\delta - \cos\phi \sin\delta \cos H \bigr),

   the position angle of the zenith seen from the direction, North through
   East. Each direction's receptors follow its own vertical circle: the
   per-direction rotation of pyuvsim, matvis, WODEN and OSKAR (up to OSKAR's
   sense), and exactly what ``jones.P`` applied to an ``alt-az`` mount before.
   Undefined at the zenith: a source **exactly** there (altitude
   :math:`\pi/2` in binary64) is rejected with ``ReceptorFrameDomainError``,
   so round-off never decides the feed orientation.
``ludwig3``
   The ground-fixed frame:

   .. math::

      \beta = \psi_b(s) + \pi - A_b(s) + \gamma_p + \nu_p\,\mathrm{el}_b,

   Ludwig's third definition of co-polarization (A. C. Ludwig, IEEE Trans.
   Antennas Propag. 21, 116, 1973) about the antenna's boresight.
   :math:`\psi_b` is the position angle of the boresight seen from :math:`s`
   and :math:`A_b` the azimuth of :math:`s` about the boresight, both North
   through East in the antenna's beam frame (the frame its pointing offset
   defines); :math:`\gamma_p` is the parked feed angle and
   :math:`\mathrm{el}_b` the boresight elevation. The pair is orthonormal at
   every direction, equals the feeds' own ground orientation at the boresight
   (``X`` is ground East at a zenith boresight with :math:`\chi = 0`), and is
   regular over the whole visible hemisphere: :math:`\psi_b - A_b` is smooth
   through the boresight where each alone is not. It is a rotation, not a
   projected dipole; the non-orthogonal, unequal response of a real crossed
   dipole is the full-efield ``short_dipole`` beam's
   (:doc:`beam_models`).

The frame acts on every antenna whose receptors have no orientation of their
own: a scalar beam, or a squinted one built from it, on a ``fixed``,
unspecified, ``alt-az`` or Nasmyth mount. It never rotates an ``equatorial``
antenna (its feeds track the sky, so the celestial frame is its physics) nor a
full-efield beam (a ``uvbeam_peak_common_v1`` BeamFITS file or the analytic
``short_dipole``), whose ``E`` already carries the rotation into its own feed
frame.

Verification: ``ludwig3`` matches the vector Ludwig-3 co-polar axis to
:math:`1.4\times10^{-14}` rad and ``az_za`` the vector vertical-circle axis to
:math:`1.2\times10^{-15}` rad, over 2,000 to 3,000 random directions each, with
and without pointing offsets (``tests/unit/test_jones/test_receptor_frame.py``);
``az_za`` reproduces the former ``jones.P`` cubes bit for bit and pyuvsim's
polarized cube as before (``tests/crossvalidation``).

Mounts
~~~~~~

:math:`\nu_p` is the signed elevation coefficient of each antenna's
``mount_type``:

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - ``mount_type``
     - :math:`\nu`
     - Meaning
   * - ``alt-az``
     - ``0``
     - dish turns in azimuth and elevation
   * - ``equatorial``
     - ``0``
     - the feeds track the sky; never rotated by the frame
   * - ``fixed``
     - ``0``
     - the feeds are fixed to the ground
   * - ``alt-az+nasmyth-r``
     - ``+1``
     - Nasmyth right: ``+ el``
   * - ``alt-az+nasmyth-l``
     - ``-1``
     - Nasmyth left: ``- el``

An **unspecified** mount is the ``fixed`` case. A dataset or known telescope
carries its mounts; a local layout takes them from ``instrument.mount_type``
and ``instrument.mount_overrides`` (see :doc:`instrument_resolution`). Under ``az_za`` the elevation
is the direction's own, as ``jones.P`` applied it; under ``ludwig3`` it is the
boresight's, a constant turn of the feeds relative to the dish. The sign of the
Nasmyth term is the one the receptor rotation has always used; its
verification from first principles is queue row 99 (owner decision D18).

Configuration
~~~~~~~~~~~~~

.. code-block:: yaml

   receptors:
     frame: ludwig3            # celestial | az_za | ludwig3; no default
     antenna_geometry: per_antenna   # | array_reference; required with az_za, ludwig3
     default:
       basis: linear
       parked_feed_angle_deg: 30.0   # only for a rotating dish parked at the zenith

``frame`` is **required** exactly when it can change the result: when the sky
carries Stokes ``Q`` or ``U`` (point-source reference or per-channel values, or
HEALPix ``q_maps``/``u_maps``), or when the antennas it acts on would not all be
rotated alike (mixed mount types, different pointing offsets, or a mix with
equatorial or full-efield antennas). A run that needs it and omits it is
rejected after the sky is loaded and before the solver runs, with
``ReceptorFrameRequiredError`` naming the three values. A homogeneous array
under a Stokes ``I`` (and ``V``) sky needs no setting: a common real rotation on
both sides of a baseline commutes with an unpolarized (and a circularly
polarized) coherency.

``antenna_geometry`` is required with ``az_za`` and ``ludwig3`` and refused
without them: whose vertical and boresight the angles are about, each antenna's
or the array reference position's (:ref:`antenna-geometry`).

``parked_feed_angle_deg`` is the rotation of a parked dish's feed frame about
the zenith, measured North through East like ``feed_rotation_deg`` and added to
it. Under ``ludwig3`` it is **required** for every ``alt-az`` or Nasmyth
antenna whose boresight is exactly the zenith (no pointing offset, or one with
a zero tilt): such a dish has no azimuth, so nothing else fixes which way its
feeds point. It is rejected wherever it would not be read: under any other
frame, on a ``fixed``, unspecified or ``equatorial`` antenna, and on a dish
whose pointing offset tilts its boresight off the zenith
(``ParkedFeedAngleError``). For an ``alt-az`` dish whose boresight a
``beams.pointing`` offset tilts off the zenith, ``ludwig3`` takes the feed
azimuth from the offset's ``azimuth_offset_deg`` (the beam frame's own
orientation), so a parked feed angle is then rejected. With a pure-azimuth
pointing offset (zero tilt) the dish's beam frame is already turned by that
azimuth, and the parked angle adds to it.

There is no ``jones.P`` block any more; a document that still writes one is
rejected with guidance naming ``receptors.frame``.

The ``mmode`` solver applies the same rule (an omitted frame where it matters
is rejected with ``ReceptorFrameRequiredError``) and the same three frames,
through the ``rime`` solver's own frame term, re-expressed in its frozen
``CIRS(t0)`` basis. ``az_za`` is singular at the zenith, the beam's peak, and
``celestial`` at the poles; under ``mmode`` the ``lmax`` a polarized run needs
grows as a source comes closer to that point (:ref:`what converges <mmode-singular-bases>`).

Rejections
~~~~~~~~~~

* An antenna whose ``mount_type`` is outside the five above is rejected (R12):
  *"antenna 3 has mount_type=phased, which the receptor frame does not model;
  supported mounts are alt-az, equatorial, fixed, alt-az+nasmyth-l,
  alt-az+nasmyth-r."*
* A rotating mount no longer needs a Jones term (rule R15 is gone): the frame
  decides how its feeds point.
* An antenna assigned a full-efield beam (``normalization:
  uvbeam_peak_common_v1`` or the analytic ``short_dipole``) must be ``fixed`` or
  carry no mount: its ``E`` already applies the complete per-direction rotation
  from the celestial ``(North, East)`` basis into the ground-fixed beam frame
  (:ref:`stage3-full-efield`), so a rotating or ``equatorial`` mount is rejected
  during setup with ``FullEfieldMountError``.

What ``P`` does and does not change
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``P`` is real and orthogonal, so :math:`P P^{T} = I_2` exactly. It moves no
  power.
* On an array whose antennas share the same angle :math:`\beta`, an
  **unpolarized** sky is untouched: :math:`R(\beta)\,I_2\,R(\beta)^T=I_2`. For a
  polarized sky that common two-sided rotation leaves Stokes ``I`` and ``V``
  invariant and rotates :math:`(Q,U)` by :math:`2\beta`. In matching circular
  coordinates it multiplies :math:`V_{RL}` by :math:`e^{-2i\beta}` and
  :math:`V_{LR}` by :math:`e^{+2i\beta}`, leaving :math:`RR` and :math:`LL`
  alone.
* On a **heterogeneous** array even an unpolarized sky is affected, because the
  two antennas no longer receive the same rotation. In matching circular
  coordinates, a baseline :math:`pq` acquires factors
  :math:`(e^{-i(\beta_p-\beta_q)},e^{-i(\beta_p+\beta_q)},
  e^{+i(\beta_p+\beta_q)},e^{+i(\beta_p-\beta_q)})` on
  :math:`(RR,RL,LR,LL)` respectively.
* ``P`` is achromatic. The rotation is geometric; nothing in it depends on
  frequency.
* The angles are measured about the celestial pole the sky's ``(North, East)``
  pair is built on, so the result of ``az_za`` and ``ludwig3`` does not depend
  on which pole that is.

.. _antenna-geometry:

Whose horizon: ``antenna_geometry``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``P``, ``T`` and ``Z`` read angles that belong to an antenna: the parallactic
angle, the elevation, the slant through a shell. Over an array the local vertical
turns by 0.54 arcmin per kilometre. ``receptors.antenna_geometry`` (with
``az_za`` or ``ludwig3``), ``jones.T.antenna_geometry`` and
``jones.Z.antenna_geometry`` state, each for its own term and with no default,
whose angles are used:

``per_antenna``
    Each antenna's own WGS84 vertical, latitude and longitude. A celestial source
    is at infinity, so its direction is one vector for the array and the
    antenna's altitude and azimuth are a fixed rotation of the reference ones.
    They agree with Astropy's ``AltAz`` at the antenna to the difference of
    diurnal aberration between the two sites, at most
    :math:`|\Delta\mathbf{v}|/c`: 7.3e-8 rad for 300 km.
``array_reference``
    The angles at the array reference position, for every antenna. The document
    states the error it accepts from that, in ``array_reference_tolerance``, and
    the run is **refused** when the largest error possible for one of its
    antennas and directions exceeds it. There is no limit on the array's size as
    such.

.. code-block:: yaml

   receptors:
     frame: ludwig3
     antenna_geometry: array_reference
     array_reference_tolerance:
       frame_angle_rad: 1.0e-3     # one antenna's feed angle
   jones:
     T:
       # ...
       antenna_geometry: array_reference
       array_reference_tolerance:
         slant_delay_m: 1.0e-3     # one antenna's slant delay, metres of path
         slant_opacity: 1.0e-3     # exactly when the block has an opacity, nepers
     Z:
       # ...
       antenna_geometry: array_reference
       array_reference_tolerance:
         slant_tec_tecu: 1.0e-2    # one antenna's slant column

Each quantity has its own field, because no one of them fixes the others: the
delay's error is largest near the horizon and the ``az_za`` angle's near the
zenith. The fields have no default, and they are refused with ``per_antenna``.
Each is the error of **one antenna**; a baseline between antennas on opposite
sides of the reference position can have twice it. An error :math:`x` in the angle
of both ends turns :math:`Q+iU` by :math:`2x`, 1 m of delay is :math:`0.021`
rad of phase per MHz, and 1 TECU is :math:`8.45\times10^{9}/\nu\,[\mathrm{Hz}]`
rad. A rotation measure derived from the column (``faraday_from_tec``) is covered
by ``slant_tec_tecu``: its error is at most 0.18 rad m\ :sup:`-2` per TECU, for
a 70 microtesla field.

The largest error of ``array_reference``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An antenna a distance :math:`d` away has a vertical tilted by
:math:`\theta\approx d/R_E` (1.57e-4 rad per kilometre); the code takes the angle
between the two WGS84 normals. For a direction at zenith distance :math:`z`, the
largest error over all azimuths is:

``az_za``
    :math:`\sin\delta=\sin\theta/\sin z`, the sine rule in the triangle of the
    direction and the two verticals. Within :math:`\theta` of the zenith there is
    no bound. On a Nasmyth mount the elevation term adds at most :math:`\theta`.
``ludwig3``
    :math:`\delta=|\kappa|+2\arcsin(\tan\tfrac{\theta}{2}\tan\tfrac{z}{2})`. The
    second part is the area of the triangle of the two zeniths and the direction,
    the turn a vector picks up when carried around it. :math:`\kappa` is the turn
    of local North about the vertical (the convergence of the meridians), about
    :math:`d\tan\phi/R_E` for an antenna to the East at latitude :math:`\phi`, so
    it grows towards the poles. With a pointing offset both angles are measured
    from the boresight.
``T``
    :math:`|\tau(\mathrm{el}-\theta)-\tau(\mathrm{el})|` for the slant delay or
    opacity, because the mapping functions fall with elevation and are convex.
    For a small :math:`\theta` and the flat mapping it is
    :math:`Z\,\theta\cos\mathrm{el}/\sin^2\mathrm{el}`. It has no bound where the
    antenna's own elevation could be zero. The antenna's own latitude in the Niell
    and Saastamoinen formulae is included. For ``niell`` the shape was checked
    numerically, not proved: at heights from zero to 9 km it holds from 0.005 deg
    of elevation up, and below sea level (to -1000 m) above 0.4 deg, so there a
    lower direction counts as having no bound.
``Z``
    The vertical column at each direction's own pierce point times the largest
    change of the slant factor between :math:`z-\theta` and :math:`z+\theta`, with
    :math:`\theta` between the radii of the shell's sphere. For ``gradient``,
    ``turbulent`` and ``ionex`` screens the column is the one the run computes.
    An antenna's height above the shell's sphere is
    :math:`\sqrt{E^2+N^2+(R_E+U)^2}-R_E`: one at East 1300 km and Up 0 is 131 km
    up; one on the ground there has an Up of about -134 km. The thin-shell column
    is the one crossing of a ray that starts below the shell. A ray from an
    antenna on or above it crosses it twice (below the dip of the shell's
    horizon), not at all, or only where it starts, so neither choice has a column
    for such an antenna: ``array_reference`` has no bound for any direction from
    it, and ``per_antenna`` refuses it at setup, naming it, its height and the
    shell's. The slant factors are rounded outward by :math:`4\epsilon(1+F^2)`.
    Unrounded, the bound fell short of the exact error in 4 of the 1 620 000
    directions below and in 39 297 of a second sample of 250 000, weighted to
    the zenith and to small tilts, where the bound is a small difference of two
    factors; next to a ray that grazes the shell
    :math:`F=1/\sqrt{1-x^2}` loses about :math:`\epsilon F^2` of its precision
    (up to :math:`0.66\,\epsilon F^2` against 60-digit arithmetic). Against the
    forward ray from each antenna in 50-digit arithmetic, over 1 620 000 random
    directions (shells of 100, 350 and 450 km; antennas from 1 um under the shell
    to 5 % of its radius above it; elevations from 0.0006 deg), the rounded
    bound was never exceeded, the largest ratio of error to bound was
    :math:`1-5.7\times10^{-14}`, and every direction from an antenna on or above
    the shell had no bound.

None of these is an expansion in :math:`\theta`. Evaluated with Earth-fixed
vectors (verticals from Astropy's ``EarthLocation``, 1440 azimuths, 72 antenna
directions), the largest error never exceeded the bound and equalled it to the
four digits compared, at distances of 14 m, 1, 10, 100 and 300 km, elevations of
80, 30 and 10 deg and latitudes of -30.72, 52.9 and 78 deg. The bound is not sharp in
two cases: a Nasmyth feed under ``az_za``, where it can be :math:`\sqrt 2` too
large, and ``ludwig3`` with a pointing offset, where the direction farthest from
the boresight need not lie on the worst side (2.3 times too large at 80 deg of
elevation with a 17 deg offset).

The bound for an antenna 1 km away (latitude -30.72 deg):

=========  ===============  =================  ===========================  =================================
Elevation  ``az_za`` angle  ``ludwig3`` angle  ``T``, 2.3 m zenith delay    ``Z``, 10 TECU, 350 km shell
=========  ===============  =================  ===========================  =================================
80 deg     9.1e-4 rad       1.1e-4 rad         0.065 mm                     2.5e-4 TECU
30 deg     1.8e-4 rad       1.8e-4 rad         1.3 mm                       3.3e-3 TECU (0.19 rad at 150 MHz)
10 deg     1.6e-4 rad       2.2e-4 rad         12 mm (0.35 rad at 1.4 GHz)  5.2e-3 TECU (0.30 rad at 150 MHz)
=========  ===============  =================  ===========================  =================================

The bounds grow in proportion to the distance to within 10 % up to 100 km. At
300 km the last row is 4.8e-2 rad, 6.7e-2 rad, 4.9 m and 1.7 TECU.

**When it is checked.** The bounds need the run's directions. A ``rime`` run
checks every time sample of every sky component before it solves, on the
direction batches the solvers build (the nodes of a ``sphere_exact`` Gaussian
included), in the solve's order and with the ``T`` and ``Z``
``minimum_elevation_deg`` floors first, as the solve applies them, and refuses
with the first refusal a single-worker solve of these terms would raise; the solve
checks again as it computes. ``radiosim validate`` cannot tell. Every
direction above the horizon counts, however faint: a source that transits close to
the zenith refuses an ``az_za`` run. Antennas the frame does not rotate
(``equatorial`` mounts, full-efield beams) do not count for ``receptors``. The
``mmode`` solver checks the sources, a Gaussian at its centre, at every time
sample before it starts; ``T`` and ``Z`` it checks as it computes. The refusal
names the antenna with the largest error, its distance, the bound, and
``per_antenna``; for an antenna on or above the ionosphere's shell it says
instead that ``per_antenna`` refuses that antenna as well.

End to end, the largest change of a visibility from one choice to the other,
relative to the largest visibility, for five polarized sources (one about 1 deg
from the zenith) at 150 MHz:

========================  ===========  ===========  =======  =======
Array                     ``az_za``    ``ludwig3``  ``T``    ``Z``
========================  ===========  ===========  =======  =======
5 antennas within 15 m    1.5e-4       1.9e-6       1.6e-6   1.1e-4
cross of 900 m arms       1.1e-2       1.2e-4       9.6e-5   6.4e-3
cross of 150 km arms      1.6          1.9e-2       1.7e-2   0.34
========================  ===========  ===========  =======  =======

Two parts of the model stay at the array reference position under both choices:
the solver's horizon mask, and the primary beam ``E``, including the sky rotation
inside a full-efield beam. For parked antennas hundreds of kilometres apart the
beams therefore point at the reference zenith, not at each antenna's own.

With ``per_antenna``, a direction above the reference horizon can be below an
antenna's. ``T`` has no slant path there and refuses the run, naming the antenna
row; so does a ``minimum_elevation_deg`` above zero, which is compared with the
antenna's own elevation. ``Z`` with a floor of zero evaluates such a direction,
because the ray's crossing of the shell is still defined.

Polarization-frame accuracy boundary
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

RadioSim evaluates that geometry in its operational apparent frame. It first
transforms each catalogue ICRS direction to topocentric ``AltAz``, then inverts
that about the Celestial Intermediate Pole (CIP), the pole Astropy's transform
turns about, to recover the hour angle, declination and right ascension of date.
They are Astropy's ``TETE`` coordinates for the site: to 5e-15 rad in declination
and 1e-14 rad in right ascension over 300 directions at each of five latitudes
and two epochs. Earlier releases took the pole along the Earth-fixed axis, at the
site's geodetic latitude, 1.6e-6 to 2.2e-6 rad away at the epochs measured (polar
motion); under ``celestial`` that turned Q and U by the same order.

The direct point and HEALPix solvers transport each catalogue tangent basis
into this operational basis before constructing coherency matrices. A shared
host-side implementation (``core/apparent_tangents.py``) differentiates the
pressure-zero Astropy ICRS-to-AltAz transform along source north in closed
form: light deflection by the Sun, aberration, and one rotation, with the
parameters Astropy's ``erfa_astrom`` provider forms for the time and site. No
finite step is taken, and a source exactly at a coordinate pole takes the
basis its longitude names. The operational hour angle and declination are
formed without cancellation within 30 degrees of a celestial pole. The
resulting local angle rotates Q/U as a spin-two field. I and V are invariant.
Transport is applied after spectral/Faraday evaluation, before any Jones terms
or source summation, and independently for every source and time; it is not a
global fitted angle.
HEALPix pixels use their declared native coordinate frame, including Galactic.

The optional pinned pyuvsim comparison uses a different tangent construction:
pyradiosky orthogonalizes a whole-sky rotation and applies source-direction
corrections. Local differentiation and that construction are not identical.
The retained fixture's raw linear residual is approximately ``6.22e-5`` after
transport, compared with ``2.05e-3`` before this correction. A source/time
reference-frame reconciliation is diagnostic only; independent spherical
position-angle tests validate the production transport directly. These numbers
are fixture-scoped and are not an all-sky accuracy bound.

T — troposphere: delay and opacity
----------------------------------

The neutral atmosphere adds excess path — a *delay* — and absorbs. Both are
scalars times the identity, so ``T`` commutes with every other term:

.. math::

   T_p(s, \nu) = a_\mathrm{op}(s, \nu)\,
       \exp\bigl(-2\pi i\, \nu\, \tau_\mathrm{trop}(s)\bigr)\, I_2,
   \qquad
   \tau_\mathrm{trop}(s) =
       \frac{\mathrm{ZHD}\, m_h(\mathrm{el}) + \mathrm{ZWD}\, m_w(\mathrm{el})}{c},

.. math::

   a_\mathrm{op}(s, \nu) = \exp\!\left(-\frac{\tau_h(\nu)\, m_h(\mathrm{el})
       + \tau_w(\nu)\, m_w(\mathrm{el})}{2}\right).

:math:`m_h` and :math:`m_w` are the configured mapping functions, the same ones
for the delay and for the opacity.

The delay is **non-dispersive**: :math:`\tau_\mathrm{trop}` does not depend on
frequency, so the phase is exactly linear in :math:`\nu`. That is what
distinguishes ``T`` from ``Z``, whose phase goes as :math:`1/\nu`; what
distinguishes it from ``Kd``, whose phase is also linear, is that
:math:`\tau_\mathrm{trop}` depends on the *direction* through the elevation
while an instrumental delay is one number per feed.

The factor of two in the opacity exponent is deliberate. ``T`` is a **voltage**
Jones matrix while the opacities :math:`\tau` are defined on **power**, so each
antenna contributes :math:`e^{-\tau m/2}` and a baseline of two identical
antennas is scaled by exactly :math:`e^{-\tau m}` in visibility amplitude.

``T`` removes power and adds none: the thermal emission of the absorbing gas
(the sky brightness it adds) is not modelled.

References: Saastamoinen (1972), AGU Geophys. Monogr. **15**, 247; Davis et al.
(1985), Radio Sci. **20**, 1593; Niell (1996), JGR **101**, 3227;
Recommendations ITU-R P.676-12 (08/2019) and P.453-14 (08/2019); Bolton (1980),
Mon. Wea. Rev. **108**, 1046; U.S. Standard Atmosphere, 1976; Thompson, Moran &
Swenson (2017) §13.1–13.2.

Heights
~~~~~~~

Each antenna is read at its **own** WGS84 ellipsoidal height: its East-North-Up
offset is carried to geocentric coordinates through the reference position's
frame and converted back. The site height plus the Up offset is not that height:
the tangent plane leaves the ellipsoid by :math:`d^2/2R`, 0.078 m at 1 km and
7.8 m at 10 km.

The Saastamoinen and Niell formulae want the height above **mean sea level**,
and RadioSim's heights are ellipsoidal. ``geoid_undulation_m`` is the height
:math:`N` of the geoid above the ellipsoid at the site (from EGM2008 or another
geoid model; RadioSim ships none and downloads none), and each antenna's height
above sea level is :math:`H = h - N`. The field is required wherever a height
above sea level is read (Saastamoinen delays, the ``niell`` mapping function,
ITU-R P.676 opacity) and refused otherwise. ``0`` states that the ellipsoidal
heights are used as heights above sea level; for a 30 m undulation that changes
the dry delay by about 8.4e-6 of itself (0.02 mm) and the Niell slant factor at
5° by about 6.6e-4. One :math:`N` is used for the whole array.

Surface weather
~~~~~~~~~~~~~~~

``surface_meteorology`` is the weather at the reference position (the resolved
instrument location):

* ``pressure_hpa`` — the **total** barometric pressure, dry air plus water
  vapour;
* ``temperature_k``;
* ``relative_humidity_percent``, ``0`` to ``100``;
* ``saturation_vapour_pressure`` — which published formula turns the humidity
  into a vapour pressure: ``itu_r_p453_water`` or ``itu_r_p453_ice``
  (ITU-R P.453-14 eq. 9, with its enhancement factor; −40 to +50 °C over water,
  −80 to 0 °C over ice) or ``bolton_1980`` (Bolton eq. 10, −30 to +35 °C). No
  default; a temperature outside the formula's range is refused, not
  extrapolated;
* ``temperature_lapse_rate_k_per_km`` — :math:`L` (6.5 in the U.S. Standard
  Atmosphere; 0 is isothermal, a negative value an inversion).

Each antenna's weather follows from the reference at its height difference
:math:`\Delta h`: :math:`T = T_0 - L\,\Delta h`, the pressure by the barometric
formula of the 1976 standard atmosphere,

.. math::

   P = P_0 \left(\frac{T}{T_0}\right)^{g_0 M / (R L)}
   \quad\bigl(P = P_0\, e^{-g_0 M \Delta h / (R T_0)} \text{ for } L = 0\bigr),

and the vapour pressure from the relative humidity, held fixed, at the
antenna's temperature and pressure. The pressure lapse is what makes the dry
delay fall with height: 100 m up is about 12 hPa and 27 mm of zenith delay less.
Before this, one configured pressure was used at every height and the only
height dependence was Saastamoinen's gravity term, +0.065 mm per 100 m — the
wrong sign and about 400 times too small.

Zenith delays
~~~~~~~~~~~~~

``ZHD``, the zenith hydrostatic (dry) delay, is either written out
(``kind: explicit``, applied unchanged at every antenna) or computed
(``kind: saastamoinen``) from each antenna's own pressure and height:

.. math::

   \mathrm{ZHD} = \frac{0.0022768\, P}
       {1 - 0.00266 \cos 2\phi - 0.00028\, H_\mathrm{km}}.

About 2.31 m at standard sea-level pressure. With ``kind: saastamoinen``,
``wet_model`` is required: ``saastamoinen`` computes Saastamoinen's wet delay

.. math::

   \mathrm{ZWD} = 0.002277 \left(\frac{1255}{T} + 0.05\right) e

from each antenna's temperature and vapour pressure (about 0.10 m at 15 °C and
60 % humidity), and ``explicit`` takes ``zenith_wet_delay_m`` — for a wet delay
measured by a radiometer or GNSS — at every antenna.

Mapping functions
~~~~~~~~~~~~~~~~~

``mapping_function`` is **required**, with no default: which atmosphere model a
run uses is a scientific decision, and a block that omits it is rejected by
name. It carries both the delay and the opacity from zenith to the slant path.

``simple`` is the flat-atmosphere :math:`1/\sin(\mathrm{el})`. ``niell`` is the
Niell (1996) three-term continued fraction

.. math::

   m(\mathrm{el}) = \frac{1 + \dfrac{a}{1 + \dfrac{b}{1 + c}}}
       {\sin \mathrm{el} + \dfrac{a}{\sin \mathrm{el} +
        \dfrac{b}{\sin \mathrm{el} + c}}}

with his published coefficients: latitude- and season-dependent for the
hydrostatic component (plus his height correction), latitude-dependent only for
the wet one, because water vapour is not in hydrostatic equilibrium. Each
hydrostatic coefficient :math:`\xi \in \{a, b, c\}` is

.. math::

   \xi(\phi, t) = \xi_\mathrm{avg}(|\phi|)
       - \xi_\mathrm{amp}(|\phi|) \cos\!\left(2\pi\,\frac{t - 28}{365.25}\right),

linear in :math:`|\phi|` between the tabular latitudes 15°–75° and constant
outside them, with :math:`t` the day of year (1.0 at 1 January 00:00 UTC) and
half a year (182.625 days, half the sinusoid's period, so that the hemispheres
are antisymmetric in time; some implementations round it to 183) added to the
phase south of the equator. The amplitudes are
positive and a larger coefficient means a smaller mapping function, so the
hydrostatic function peaks in the local winter, when the atmosphere is coldest
and shallowest. Niell's eq. (5) as printed in JGR adds the amplitude instead;
that plus sign is a recognised misprint (RTKLIB's ``tropmapf()`` notes the
paper "has bugs in eq.(4) and (5)", Foelsche & Kirchengast 2002 eq. 10 prints
the minus sign, and Niell's own Fig. 2 shows the hydrostatic function largest
in winter). The continued fraction above is likewise the corrected form of his
eq. (4). The height correction adds
:math:`\bigl(1/\sin \mathrm{el} - m(\mathrm{el}; a_\mathrm{ht}, b_\mathrm{ht},
c_\mathrm{ht})\bigr)\, H_\mathrm{km}`, linear in the height above sea level and
applied to a site below sea level as well. Niell gives his functions for
elevations down to 3°.
At or below the horizon there is no slant path, and both ``niell`` and
``simple`` raise a ``ValueError`` naming the elevation, as does the opacity
factor, which below the horizon would be a gain; the
solvers' strict horizon mask never passes them such a direction. Just above the
horizon, below about 5.6e-309 rad, ``1 / sin(el)`` and the hydrostatic height
correction can pass the largest float64; a value that float64 can hold is
returned, and one it cannot raises ``OverflowError`` naming the cause. There ``T``
is returned wherever its delay phase is a finite float64. Where the phase is not,
``T`` is exactly zero if the opacity factor rounds to zero, and raises the same
error for its delay phase if it does not. An elevation between 90° and 180° is read as a
direction past the zenith, ``180° - el`` above the horizon on the opposite
azimuth, and maps through ``sin(el)`` like its reflection. Both functions are exactly
``1`` at zenith, which is what makes a *zenith* delay meaningful. At 5° elevation and
45° N at sea level the hydrostatic function runs from 10.152 on day 28 to 10.106
half a year later, against the flat-atmosphere 11.47. At 10° the opacity airmass
under ``niell`` is 5.556 (hydrostatic) and 5.657 (wet) against the flat 5.759.

Opacity
~~~~~~~

The optional ``opacity`` block resolves one zenith power opacity per antenna and
channel, split into a part carried by :math:`m_h` and a part carried by
:math:`m_w`. Two models:

* ``model: itu_r_p676_12_annex2`` — Recommendation ITU-R P.676: the Annex 1
  line-by-line specific attenuation of oxygen (44 lines, the Debye and nitrogen
  continua) and water vapour (35 lines, including the wet-continuum
  pseudo-line), times the closed-form P.676-12 Annex 2 equivalent heights, at
  each antenna's own weather. Oxygen goes with :math:`m_h`, water vapour with
  :math:`m_w`; under ``simple`` that is the Recommendation's cosecant law
  (eq. 40) exactly. ``water_vapour`` is required: ``surface_density`` uses the
  water-vapour equivalent height from the surface humidity, and
  ``integrated_water_vapour`` uses the Recommendation's section 2.3 method from a
  measured column ``integrated_water_vapour_kg_per_m2`` (the method it prefers
  when a column is known). The edition is in the name because P.676-13 replaced
  the closed-form oxygen equivalent height by a data file RadioSim does not
  ship. Reproduces the ITU validation examples for P.676-12 to their six printed
  decimals. The Recommendation's own limits are refused, not extrapolated:
  channels below 1 GHz or above 350 GHz, channels within 0.5 GHz of a line
  centre (most of 50–70 GHz, and around 22.2, 118.8, 183.3 and 325 GHz), an
  antenna more than 10 km above sea level, and ``minimum_elevation_deg`` below 5.
  At a 15 °C, 60 %, 1013.25 hPa sea-level site the zenith opacity is 0.0073 at
  1.4 GHz, 0.096 at 21.4 GHz and 0.101 at 41.4 GHz.
* ``model: per_channel`` — ``zenith_opacity``, one value per channel in channel
  order (the count must match the run's channels), applied at every antenna and
  carried by the ``mapping_component`` named (``hydrostatic`` or ``wet``,
  required). This is the route below 1 GHz, where P.676 does not apply (an
  extrapolation of its Annex 1 gives about 2e-4 dB/km of oxygen absorption at
  100 MHz), and for an opacity measured with a tipping radiometer.

Configuration
~~~~~~~~~~~~~

.. code-block:: yaml

   jones:
     T:
       zenith_delay:
         kind: saastamoinen            # explicit | saastamoinen
         wet_model: saastamoinen       # saastamoinen | explicit (+ zenith_wet_delay_m)
       surface_meteorology:            # required by saastamoinen and P.676
         pressure_hpa: 1013.25         # total barometric pressure
         temperature_k: 288.15
         relative_humidity_percent: 60.0
         saturation_vapour_pressure: itu_r_p453_water
         temperature_lapse_rate_k_per_km: 6.5
       geoid_undulation_m: 20.0        # N at the site; H = h - N
       mapping_function: niell         # simple | niell; required, no default
       antenna_geometry: per_antenna   # | array_reference; required, no default
       minimum_elevation_deg: 5.0
       opacity:                        # optional; absent means transparent
         model: itu_r_p676_12_annex2   # or per_channel
         water_vapour: surface_density # or integrated_water_vapour

With ``kind: explicit`` the delays are ``zenith_hydrostatic_delay_m`` and
``zenith_wet_delay_m``. ``minimum_elevation_deg`` is **required**: where a model
stops being trusted is a scientific decision, and a default would make it
RadioSim's. Write ``0.0`` to accept every direction the horizon mask passes
(not with P.676 opacity). Every input a model reads is required, and every input
nothing reads is refused: ``surface_meteorology`` without Saastamoinen or P.676,
or ``geoid_undulation_m`` with only explicit delays, ``simple`` mapping and a
per-channel opacity, is an error, not a silent no-op.

``antenna_geometry`` is required: the elevation in :math:`m_h` and :math:`m_w`
and the latitude in the Niell and Saastamoinen formulae are each antenna's own
(``per_antenna``) or the array reference position's (``array_reference``, which
needs an ``array_reference_tolerance``). See :ref:`antenna-geometry`.

What an interferometer actually sees
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``T``'s delay is a **scalar**, so on an array whose antennas resolve to the same
zenith delay and use the same elevation (``array_reference``) it enters the RIME as :math:`e^{i\phi} C_s e^{-i\phi} = C_s` and
cancels *exactly*, source by source and baseline by baseline. That is
interferometry rather than a limitation of this implementation: an
interferometer measures the **differential** delay between two antennas.

With ``per_antenna`` geometry two antennas see one source at two elevations, so
even equal zenith delays leave a differential delay, in proportion to their
distance. The other thing that breaks the symmetry in RadioSim's model is the
antennas' own heights: their pressures, temperatures and humidities differ through the lapse, and the heights
enter the Saastamoinen formula and the Niell height correction. An array on a
slope has a real tropospheric phase; so, slightly, does a flat one, whose outer
antennas stand above the ellipsoid at the centre. The opacity is different: it
attenuates each antenna's voltage, so it changes the visibilities of any array
at all. A turbulent screen, and weather that varies across the array other than
by height, are not modelled.

Rejections
~~~~~~~~~~

* A negative ``zenith_opacity`` in a ``per_channel`` table is rejected — *"a
  negative opacity would amplify."*
* A ``T`` with no delay and no opacity is rejected as an identity, like every
  other term that cannot change the visibilities.
* P.676 opacity outside the Recommendation's range, a saturation formula outside
  its temperature range, and a ``per_channel`` table of the wrong length are
  rejected at resolution, naming the value.
* A direction below ``minimum_elevation_deg`` that survived the horizon mask is
  rejected **when the solver evaluates it**, not at parse time: the condition is
  about directions, and no direction exists before the solver resolves one. The
  message names both things you can change — the minimum elevation and the
  horizon mask.


Z — ionosphere: dispersive phase and Faraday rotation
------------------------------------------------------

One factor with two physically distinct halves, sharing one electron column:

.. math::

   Z_p(s, \nu) = \exp\bigl(i \phi_\mathrm{TEC}\bigr)\, F(\psi_F),
   \qquad
   \phi_\mathrm{TEC} = +\frac{2 \pi k_\mathrm{TEC}\, \mathrm{sTEC}(s)}{\nu},
   \qquad
   \psi_F = \mathrm{RM_{ion}} \lambda^2,

.. math::

   F(a) = \begin{bmatrix} \cos a & -\sin a \\ \sin a & \cos a \end{bmatrix}
        = R(a)^{T}.

The dispersive half is a **scalar** phase — it commutes and does not touch
polarization — and scales exactly as :math:`1/\nu`. The Faraday half is a real
rotation and scales exactly as :math:`1/\nu^2` through :math:`\lambda^2`. The
two are separable by that difference alone: halve the frequency and the phase
doubles while the rotation angle quadruples.

:math:`k_\mathrm{TEC} = K \times 10^{16} / c = 1.34453659 \times 10^{9}`
Hz TECU⁻¹ with :math:`K = e^2 / (8 \pi^2 \epsilon_0 m_e) = 40.308193`
m³ s⁻² from the CODATA 2022 constants: the standard
:math:`K\, \mathrm{TEC}/\nu^2` excess path written as a phase, with one TECU
being :math:`10^{16}` electrons m⁻².

**The sign is a phase advance.** A plasma has refractive index
:math:`n = 1 - K\, N_e/\nu^2 < 1`, so the excess *phase* path is
:math:`-K\, \mathrm{TEC}/\nu^2` while the excess *group* path is
:math:`+K\, \mathrm{TEC}/\nu^2`: the ionosphere advances the carrier and
delays the envelope. RadioSim maps a delay :math:`\tau` to
:math:`e^{-2\pi i \nu \tau}` everywhere (``Kd``, ``Rc``, ``T`` and the
geometric :math:`K = e^{-2\pi i\, \vec b \cdot \vec s}` with
:math:`\vec b = \vec x_q - \vec x_p`), so the ionospheric phase is
:math:`e^{+2\pi i k_\mathrm{TEC}\, \mathrm{sTEC}/\nu}` — positive for a
positive column — and its group delay
:math:`-\frac{1}{2\pi}\,\mathrm{d}\phi_\mathrm{TEC}/\mathrm{d}\nu =
+k_\mathrm{TEC}\,\mathrm{sTEC}/\nu^2` is positive.

The visible consequence is the direction of refraction. Under a column that
grows along :math:`\hat x` on the ground, a baseline picks up
:math:`\phi_p - \phi_q = -2\pi k_\mathrm{TEC}(\mathrm{sTEC}_q -
\mathrm{sTEC}_p)/\nu`, the geometric phase of a source displaced by
:math:`\delta\theta = K\, \partial\mathrm{TEC}/\partial x\,/\nu^2`
radians **toward higher TEC**: the wavefront is advanced where the column is
larger, so it arrives as if from that side. At 150 MHz a 0.01 TECU km⁻¹
gradient moves sources by about 37 arcsec.

``F`` is the **transpose** of the rotation ``C`` and ``P`` use, and the
difference is observable. ``R`` rotates the *frame* and therefore lowers the
observed polarization angle; Faraday rotation rotates the *field* and raises it.

References: Thompson, Moran & Swenson (2017) §13.3 and eq. 13.128; Intema et al.
(2009), A&A **501**, 1185; Mevius et al. (2016), RaSc **51**, 927;
Sotomayor-Beltran et al. (2013), A&A **552**, A58.

The slant mapping
~~~~~~~~~~~~~~~~~

The slant column comes from the configured vertical one by the thin-shell
mapping at shell height :math:`h`:

.. math::

   \mathrm{sTEC}(s) = \frac{\mathrm{VTEC}}
       {\cos\left(\arcsin \dfrac{R_E \cos \mathrm{el}}{R_E + h}\right)},
   \qquad R_E = 6371\ \mathrm{km}.

Unlike ``T``'s mapping function this is **bounded** — about 3.14 at the horizon
for a 350 km shell — so ``Z`` cannot produce an unbounded phase. What fails at
low elevation is the thin-shell approximation itself, which is why ``Z`` carries
a minimum elevation too.

Four vertical-TEC models are offered:

* ``constant`` — one vertical column for the whole array. With
  ``antenna_geometry: array_reference`` every antenna sees the same scalar phase
  for a given direction, so it cancels source by source on every baseline and
  changes no visibility. With ``per_antenna`` the slant factors of two antennas
  differ, and so do their phases.
* ``gradient`` — a linear gradient in topocentric East and North. This is the
  minimal model that makes the phase differ between antennas. What "per
  kilometre" is measured along is a required choice (below).
* ``turbulent`` — a seeded von Kármán or Kolmogorov screen added to a background
  column, optionally drifting with frozen flow (below).
* ``ionex`` — the vertical column read from IONEX 1.x global maps (below).

Where a gradient is evaluated
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``evaluated_at`` is required with ``kind: gradient``; its three values are three
different statements about the ionosphere:

``pierce_point_shell``
    :math:`\mathrm{VTEC} = V_0 + \vec g \cdot \vec x`, with :math:`\vec x` the
    arc on the shell from the point above the array reference position to the
    antenna's own pierce point.
``pierce_point_ground_projected``
    The same point, with the arc projected to the ground, so it is
    :math:`R_E/(R_E+h)` as long.
``antenna``
    :math:`\mathrm{VTEC} = V_0 + \vec g \cdot \vec b`, with :math:`\vec b` the
    antenna's own offset: one vertical column per antenna, the same in every
    direction before the slant factor (the isoplanatic reading).

The pierce points come from intersecting each antenna's ray with the shell in
three dimensions. Two parallel rays a distance :math:`b` apart cross the shell
:math:`b` apart at zenith, but only :math:`b \cos z/\cos z'` apart along the
azimuth at zenith angle :math:`z`. So the readings differ. Differential slant
column of an eastward 3 km baseline seen due East, for a 350 km shell and a
gradient of (0.05, 0.03) TECU km⁻¹:

=========  ======================  ==================================  ============
Elevation  ``pierce_point_shell``  ``pierce_point_ground_projected``   ``antenna``
=========  ======================  ==================================  ============
90°        0.1500 TECU             0.1422 TECU                         0.1500 TECU
70°        0.1575 TECU             0.1493 TECU                         0.1586 TECU
45°        0.1926 TECU             0.1825 TECU                         0.2021 TECU
20°        0.2483 TECU             0.2354 TECU                         0.3300 TECU
=========  ======================  ==================================  ============

The pierce points are each antenna's own under either ``antenna_geometry``. The
slant *factor* follows that field: the shell's crossing angle of the antenna's
own ray (``per_antenna``), or the reference elevation's for every antenna
(``array_reference``, which needs an ``array_reference_tolerance``). See
:ref:`antenna-geometry`.

Turbulent screens and frozen flow
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A ``turbulent`` screen is a Gaussian random vertical-TEC fluctuation with the
power spectrum :math:`\Phi(\kappa) = A\,(\kappa^2 + \kappa_0^2)^{-11/6}`. With
:math:`D(r) = 2\int \mathrm{d}^2\kappa\, \Phi\,(1-\cos \kappa\cdot r)`, the pure
power law gives :math:`D(r) = K_D A\, r^{5/3}`, :math:`K_D = 14.0534`. Every
choice is required:

``strength``
    ``r0`` (Fried's length of the *phase* at ``reference_frequency_hz`` through
    the vertical column, :math:`D_\phi = 6.8839\,(r/r_0)^{5/3}`),
    ``diffractive_scale`` (:math:`D_\phi(r_\mathrm{diff}) = 1\ \mathrm{rad^2}`
    at ``reference_frequency_hz``, the LOFAR convention) or
    ``differential_tec_rms`` (``rms_tecu`` at ``separation_m``). All three set
    the inertial-range amplitude :math:`A`; under a finite outer scale the
    realised structure function at large separations is lower, as it should be.
``outer_scale``
    ``von_karman`` with ``outer_scale_m`` (:math:`\kappa_0 = 2\pi/L_0`), or
    ``kolmogorov`` with ``largest_scale_m``: the pure law down to
    :math:`2\pi/L_\mathrm{max}`. The missing large scales make the structure
    function fall short of the pure law by a relative
    :math:`(3\pi/K_D)\,(2\pi r/L_\mathrm{max})^{1/3} = 0.6706\,(2\pi
    r/L_\mathrm{max})^{1/3}` at separation :math:`r`: 2.7 % at 1 km and 7.2 % at
    20 km for :math:`L_\mathrm{max} = 10^8` m, 12.4 % at 1 km for
    :math:`10^6` m. It falls only as :math:`L_\mathrm{max}^{-1/3}`, so 1 % at
    20 km needs :math:`L_\mathrm{max} \approx 10^{12}` m (a few hundred more
    modes). The 1 m inner cut adds a shortfall of
    :math:`(12\pi/5K_D)\,(2\pi r/1\,\mathrm{m})^{-5/3} = 0.5365\,(\dots)^{-5/3}`,
    below :math:`10^{-4}` beyond 5 m.
``screen_plane``
    ``ground_projected`` or ``shell``: arcs to each antenna's own pierce point,
    projected to the ground or on the shell (:math:`(R_E+h)/R_E` as long). The screen's lengths and its drift
    velocity are measured in this plane.
``seed``
    The realisation, an integer in :math:`[0, 2^{63})`.

The screen is a sum of Fourier modes evaluated exactly at every pierce point,
so it has no grid and no interpolation artefact. The wavenumber plane from the
lowest wavenumber to :math:`2\pi / 1\ \mathrm{m}` is cut into 16 log-spaced
radial bins per decade and 8 sectors; each cell holds one mode with its exact
spectral weight, a wavenumber drawn inside the cell with density
:math:`\propto \Phi`, and two standard normals. The ensemble structure function
therefore equals the continuous one over that band; one realisation is not
ergodic. Every draw comes from Philox4x32-10 under this screen's own key, so the
screen depends on the seed alone — not on the backend, the worker count, or the
antennas and times of the run. Measured: with :math:`L_\mathrm{max} = 10^6` m,
over 800 realisations, the structure function equals the band-limited law
(Fried's law minus the shortfall above) to within 0.6 % ± 0.9 % at 50 m, 1 km
and 3 km, where that law is 4.6 %, 12.4 % and 18 % below Fried's; a von Kármán
screen agrees with its closed form from 200 m to 40 km within four standard
errors.

An optional ``drift`` moves the screen rigidly. Its value at position
:math:`x` and time :math:`t` is the static value at
:math:`x - v\,(t - t_\mathrm{ref})`, with :math:`t - t_\mathrm{ref}` in SI seconds
from the required ``reference_epoch_utc``, so a run over some of the times gets
the same values at those times as the full run. The velocity is
``east_north`` (components) or ``speed_azimuth`` with an azimuth from North
through East and a required ``azimuth_names``: ``toward`` (the direction the
screen moves to) or ``from`` (the direction it comes from, the wind
convention).

A ``gradient`` takes the same ``drift``, but only together with
``faraday_from_tec`` (below). Translating a linear gradient adds a uniform
column. Through the dispersive phase a uniform column cancels in every
correlation, so the drift would be a configured effect with no effect and is
refused; through a rotation measure derived from the column it turns the
polarization of every antenna, which polarized visibilities see.

.. code-block:: yaml

   jones:
     Z:
       tec:
         kind: turbulent
         vertical_tec_tecu: 15.0
         strength: {kind: r0, r0_m: 5000.0, reference_frequency_hz: 1.5e8}
         outer_scale: {kind: von_karman, outer_scale_m: 30000.0}
         screen_plane: shell
         seed: 20261211
         drift:
           velocity:
             kind: speed_azimuth
             speed_m_per_s: 150.0
             azimuth_deg: 60.0
             azimuth_names: toward
           reference_epoch_utc: "2025-01-01T00:00:00"
       antenna_geometry: per_antenna
       minimum_elevation_deg: 5.0

IONEX maps
~~~~~~~~~~

``ionex`` reads two-dimensional TEC maps, and RMS maps when present, from an
IONEX 1.x file (Schaer, Gurtner & Feltens 1998) with a reader in RadioSim and no
new dependency. ``time_interpolation`` is required: ``rotated_linear`` (the
standard's recommendation: each map turned about the polar axis by the Earth's
rotation since its epoch, 360° per day, then weighted linearly), ``linear``,
``rotated_nearest`` or ``nearest``. ``spatial_interpolation`` is required:
``bilinear`` (the standard's 4-point formula) or ``nearest``.

The shell is the file's own: its ``BASE RADIUS`` and single-layer ``HGT1``. The
pierce point is found on that sphere from the antenna's geocentric latitude
(the standard tabulates geocentric latitude) and from the direction's elevation
and azimuth at that antenna, so the rays of two antennas are parallel: 3 km apart
on the ground they cross a 450 km shell 3000 m apart at 90 deg of elevation and
2142 m apart at 20 deg. Earlier releases used the reference position's elevation
at every antenna, which put them 3212 m apart at every elevation, so the
differential column was 7 to 50 % too large. ``shell_height_km`` is therefore
refused with ``ionex``. The file enters ``jones_sha256`` by its SHA-256, not by
its path; a relative path resolves against the document.

``slant_mapping`` is required and turns the interpolated vertical column into
the slant one. ``thin_shell`` is :math:`1/\cos z'` on the file's layer.
``modified_single_layer`` is the MSLM of Schaer and CODE,
:math:`1/\cos z''` with :math:`\sin z'' = R \sin(\alpha z)/(R + H)`, where
``height_km`` (:math:`H`) and ``alpha`` are required: CODE estimates its global
maps with :math:`H = 506.7` km and :math:`\alpha = 0.9782`, a fit to JPL's
extended slab model. The pierce point stays on the file's layer either way;
with :math:`\alpha = 1` and :math:`H` the layer height the MSLM is the thin
shell.

The file's ``MAPPING FUNCTION`` record (``COSZ``, ``QFAC``, ``NONE`` or absent)
describes how the producer estimated the maps and is recorded; it does not gate
the file, because the values are vertical TEC in every case. CODE's production
maps say ``NONE``.

Height maps, which the standard's own two-dimensional example carries, are
read: maps of zeros describe the one shell at ``HGT1`` and are accepted and
recorded; a non-zero or unavailable height describes a layer of varying height,
which a thin shell does not model, and is refused.

Refused: three-dimensional maps; height maps that are not zero everywhere; a
map with a negative value; a run whose times reach outside the maps (they are
not extrapolated); a pierce point outside the map's latitudes, or one whose
interpolation needs a ``9999`` value.

.. code-block:: yaml

   jones:
     Z:
       tec:
         kind: ionex
         file: COD0OPSFIN_20250010000_01D_01H_GIM.INX
         time_interpolation: rotated_linear
         spatial_interpolation: bilinear
         slant_mapping:
           kind: modified_single_layer
           height_km: 506.7
           alpha: 0.9782
       antenna_geometry: per_antenna
       minimum_elevation_deg: 10.0

Faraday rotation, and the boundary with the sky
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ionospheric rotation measure :math:`\mathrm{RM_{ion}}` has two readings, and
a ``Z`` block carries at most one:

``faraday``
    The number itself, per array or per antenna, used as written in every
    direction and at every time. This is where a value computed elsewhere goes,
    with ``RMextract`` for example.
``faraday_from_tec``
    Derived, per antenna, direction and time, from this block's own slant column
    and the geomagnetic field.

``jones.Z`` owns *ionospheric* rotation only. A source's own
``rotation_measure`` is intrinsic, belongs to the sky model, and is applied
there (:doc:`sky_models`). The two live in different objects and different
frames: they **compose**, rotating the observed polarization angle by
:math:`(\mathrm{RM_{src}} + \mathrm{RM_{ion}}) \lambda^2`, and they cannot be
configured twice by accident.

Faraday rotation from the TEC and the geomagnetic field
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With every electron on the thin shell, the line-of-sight integral is a product
at the pierce point:

.. math::

   \mathrm{RM_{ion}} = \frac{e^3}{8 \pi^2 \epsilon_0 m_e^2 c^3}
       \int n_e B_\parallel\, \mathrm{d}l
       = 2.6312 \times 10^{-13}\; \mathrm{sTEC}\; B_\parallel
       \quad [\mathrm{rad\,m^{-2}};\ \mathrm{m^{-2}},\ \mathrm{T}].

:math:`B_\parallel` is the field along the direction of propagation, **positive
toward the observer**. A positive :math:`\mathrm{RM}` raises the IAU position
angle (North through East) by :math:`\mathrm{RM}\,\lambda^2`, as a source's own
``rotation_measure`` does. The field points down in the northern hemisphere and
up in the southern one, so for 10 TECU overhead on 2025-01-01 the derived value
is +1.04 rad m⁻² at LOFAR and −0.55 rad m⁻² at HERA. At HERA it runs from −0.81 to
−0.29 rad m⁻² around the 45° circle: one number for the whole field is not a good
description of a wide one.

``sTEC`` is this block's own slant column, from any of the four TEC kinds, so the
rotation follows a drifting screen or a series of IONEX maps in time. Every
choice is required:

``field_model``
    ``igrf14``, the 14th generation International Geomagnetic Reference Field
    (1900.0 to 2030.0, degree 13), evaluated from IAGA's own coefficient table,
    which ships with RadioSim and is checked against its SHA-256.
``field_epoch``
    ``{kind: observation_time}`` reads the field at each sample's UTC date:
    linear in decimal year between the model's five-year epochs, and with its
    secular variation after 2025.0. ``{kind: fixed, decimal_year: 2025.0}`` freezes
    it at one epoch.
``pierce_point_coordinates``
    ``geocentric`` finds the pierce point on the thin shell's own spherical
    Earth, with the site at its geocentric latitude. ``geodetic`` follows the true
    ray from the WGS84 site to the height above the ellipsoid.
``field_height``
    ``{kind: screen_height}`` reads the field at the screen's shell (the file's
    with ``ionex``). ``{kind: explicit, height_km: 450.0}`` reads it where the same
    ray reaches another height; the column is unchanged.
``slant_tec``
    Asked only with the ``ionex`` ``modified_single_layer`` mapping, the one
    screen with two slant factors, and refused elsewhere:
    ``screen_slant_mapping`` uses the same column as the dispersive phase,
    ``thin_shell`` the geometric factor of the file's layer.

For 10 TECU, over a grid of 36 azimuths at 90°, 70°, 45° and 20° elevation, the
largest change of the derived value was 0.004 (HERA) and 0.007 rad m⁻² (LOFAR)
between the two coordinate readings, 0.013 at both sites between 2025.0 and
2029.0, and 0.033 and 0.094 rad m⁻² between field heights of 350 and 450 km.

.. code-block:: yaml

   jones:
     Z:
       tec:
         kind: constant
         vertical_tec_tecu: 10.0
       antenna_geometry: per_antenna   # | array_reference; required, no default
       shell_height_km: 350.0
       minimum_elevation_deg: 5.0
       faraday_from_tec:
         field_model: igrf14
         field_epoch: {kind: observation_time}
         pierce_point_coordinates: geodetic
         field_height: {kind: screen_height}

The IGRF-14 coefficients are those of IAGA Working Group V-MOD,
`doi:10.5281/zenodo.14218973 <https://doi.org/10.5281/zenodo.14218973>`_
(CC BY 4.0).

Configuration
~~~~~~~~~~~~~

.. code-block:: yaml

   jones:
     Z:
       tec:
         kind: constant             # constant | gradient | turbulent | ionex
         vertical_tec_tecu: 10.0
       antenna_geometry: per_antenna   # | array_reference; required, no default
       shell_height_km: 350.0
       minimum_elevation_deg: 5.0
       faraday:                     # optional; or faraday_from_tec, never both
         rotation_measure_rad_m2: 0.5
         per_antenna:
           - antenna: 1
             rotation_measure_rad_m2: 0.9

A ``gradient`` screen adds ``gradient_east_tecu_per_km`` and
``gradient_north_tecu_per_km``, at least one of which must be non-zero — a
gradient model with no gradient is the constant model written the long way —
and the required ``evaluated_at``.
The per-antenna override carries no ``feed``: a rotation measure is a property
of the line of sight, not of a receptor.

What an interferometer actually sees
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The dispersive phase is a **scalar**, so a ``constant`` screen evaluated with
``array_reference`` geometry — one phase that every antenna shares — cancels
exactly in :math:`J_p C_s J_p^H`, on every baseline and for any field width. That
is why the ``gradient`` model exists: it is the smallest model whose vertical
column differs between antennas. With ``per_antenna`` geometry a ``constant``
column already leaves a phase that grows with the baseline, because the antennas
look through the shell at different angles.

The Faraday half is not scalar, so it survives even when both antennas share it:
:math:`F C F^H` rotates :math:`(Q, U)` and leaves an unpolarized sky untouched.
A ``Z`` with a rotation measure, configured or derived, changes a polarized run
on any array.

Rejections
~~~~~~~~~~

* A negative ``vertical_tec_tecu`` is rejected: there is no such thing as a
  negative electron column. The same holds for the background of a
  ``turbulent`` screen and for any value of an IONEX map.
* A ``Z`` with no electrons and no rotation measure is rejected as an identity,
  including IONEX maps that are zero everywhere and a ``faraday_from_tec`` over a
  column of zero. A drift with zero velocity is
  refused, and a turbulent strength must be positive.
* A ``faraday_from_tec`` whose run, or whose fixed epoch, lies outside 1900.0 to
  2030.0 is refused; the field model is not extrapolated.
* A direction below ``minimum_elevation_deg`` is rejected when the solver
  evaluates it, exactly as for ``T``; the message names the thin-shell
  approximation rather than a divergence, because the slant factor does not
  diverge.

.. note::

   The gradient is a *local linear expansion*. Far enough from the reference
   position a steep gradient extrapolates the vertical column through zero,
   which is a column no ionosphere has. RadioSim reports what was configured
   rather than silently flooring it: a floor would make one document mean
   different things at different field widths.


M — baseline closure error
--------------------------

**Reference.** Smirnov (2011), A&A 527, A106, Sections 1.6 and 7; Thompson,
Moran & Swenson (2017), 3rd ed., Section 10.3.

A per-baseline complex error applied to the finished correlation matrix:

.. math::

   V_{pq} \;\to\; M_{pq} \odot V_{pq}

where :math:`\odot` is the element-by-element product. Each entry of
:math:`M_{pq}` multiplies the correlation of the same name, so the four entries
scale ``XX``, ``XY``, ``YX`` and ``YY`` independently.

Why it is not a Jones term
~~~~~~~~~~~~~~~~~~~~~~~~~~

Because it cannot be written as :math:`J_p C J_q^H` for any per-antenna
:math:`J`. That is the whole point of the term, and it has an observable
consequence: on a closed triangle the **closure phase**

.. math::

   \phi_c = \arg\bigl(V_{01} V_{12} V_{02}^*\bigr)

is exactly invariant under any per-antenna gain — each antenna appears once
conjugated and once not, so the gains cancel — and an enabled ``M`` moves it by

.. math::

   \Delta\phi_c = \arg M_{01} + \arg M_{12} - \arg M_{02}

with :math:`M` the internal-convention values and :math:`\phi_c` the closure
phase of the internal cube. Under ``value_convention: casa_disk`` those are the
typed entries. Under ``pyuvdata`` the internal values are the conjugates of the
typed ones, so the internal closure phase moves by minus the formula of the
typed entries, and the closure phase of the pyuvdata ``UVData`` object, which
holds the conjugate cube, moves by plus it.

Every other term on this page leaves the closure phase alone. ``M`` is the one
that does not, which is why it is the term that tests the distinction.

Configuration
~~~~~~~~~~~~~

.. code-block:: yaml

   jones:
     value_convention: casa_disk  # required: the override is complex
     M:
       # optional array-wide default, applied to every selected baseline
       matrix: [[[1.01, 0.0], [0.99, 0.0]],
                [[0.99, 0.0], [1.01, 0.0]]]
       # optional per-baseline overrides, keyed by the ordered antenna pair
       per_baseline:
         - antennas: [0, 1]
           matrix: [[[1.02, 0.03], [0.98, -0.01]],
                    [[0.97, 0.01], [1.04, 0.02]]]

.. warning::

   The value that changes nothing is **1 in every entry**, not the identity
   matrix. Under a Hadamard product ``[[1, 0], [0, 1]]`` multiplies both
   cross-hand correlations by zero and *nulls* them. A baseline that neither
   the default nor an override names carries ``[[1, 1], [1, 1]]`` and is left
   exactly alone.

The key is the ordered antenna-number pair as the resolved baseline selection
carries it, with ``ant1 <= ant2``. Writing ``[1, 0]`` for a selected ``[0, 1]``
is rejected rather than read as the conjugate baseline: the document has not
said which it meant, and RadioSim does not guess.

Rejections
~~~~~~~~~~

* A ``per_baseline`` pair the resolved baseline selection does not contain is
  rejected — including a pair of antennas that both exist but whose baseline a
  length or azimuth filter removed. An error configured for a baseline the run
  never computes is a configured effect with no effect.
* A repeated ``per_baseline`` pair is rejected.
* An ``M`` whose every resolved entry is ``1`` — including an ``M`` that
  configures neither field — is rejected as an identity.
* A **complex** parallel-hand factor on an *autocorrelation* is rejected:
  :math:`\langle E_x E_x^* \rangle` is real and has no phase for a
  multiplicative error to corrupt, and a run that produced a complex
  autocorrelation would be refused later by the Measurement Set and UVFITS
  writers. The cross-hand entries of an autocorrelation are unconstrained,
  because :math:`\langle E_x E_y^* \rangle` of one antenna is genuinely
  complex.


Q — time and bandwidth smearing
-------------------------------

**Reference.** Bridle & Schwab (1999), in *Synthesis Imaging in Radio Astronomy
II*, ASP Conf. Ser. 180, 371; Thompson, Moran & Swenson (2017), 3rd ed.,
Section 6.4.

One real factor per baseline **and per direction**, applied alongside the
Gaussian morphology envelope inside the visibility sum. (When a delay it includes
differs between an antenna's two feeds, the bandwidth factor becomes one complex
factor per product of two feeds; see below.)

.. math::

   Q_{pqs} = \operatorname{sinc}\bigl(\pi \, \Delta\nu \, \tau_{\mathrm{res}}\bigr)
             \;\operatorname{sinc}\bigl(\pi \, \Delta t \, \nu_f\bigr)

The first factor averages the visibility phase over a top-hat channel. It is
exact for delays that do not depend on frequency, because their phase is linear
in frequency. The second averages over a top-hat integration and is
**first-order**: it holds the fringe rate at its value at the sample centre, so
the change of the rate during the integration is left out (its size is measured
below). Only the phase is averaged. The beam, the source spectrum and the
amplitudes of the other Jones terms keep their values at the channel and sample
centre.

The residual delay
~~~~~~~~~~~~~~~~~~

.. math::

   \tau_{\mathrm{res}} = \frac{u l + v m + w (n - 1)}{\nu}
                        = \frac{b_E l + b_N m + b_U (n - 1)}{c}

This is the delay the correlator has **not** removed — the argument of
RadioSim's own fringe phase, divided by frequency. The ``- 1`` is what makes it
vanish at the phase centre, so bandwidth smearing does not decorrelate a source
the array is perfectly phased to.

Delays that are not geometric
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``Kd``, ``X``, ``Rc``, ``T`` and ``Z`` also give the visibility phase a slope in
frequency. Whether that slope smears the channel depends on what the term stands
for, and both readings are in use:

* A delay of the signal **before** it is channelized, such as a cable length the
  correlator did not remove, or the atmosphere. Frequencies inside the channel
  arrive with different phases and the average loses amplitude.
* A phase error **per channel**, applied after the correlator, such as a residual
  of a delay calibration. Each channel turns as a whole and loses nothing.

``bandwidth_delay_terms`` states the choice, term by term. The delay of a listed
term joins the residual delay of the bandwidth factor:

.. math::

   \tau_{\mathrm{res}} \to \tau_{\mathrm{res}} + \tau_p(\mathbf{s})
                                - \tau_q(\mathbf{s})

with :math:`\tau` the ``Kd`` delay, the slant delay of ``T``, or the group delay
:math:`+k_\mathrm{TEC}\,\mathrm{sTEC}/\nu^2` of ``Z`` at the channel centre. A
term that is not listed is applied at the channel centre only, and ``[]`` leaves
out all of them. The field is required when ``bandwidth_smearing`` is on and one
of the five terms carries a delay, and refused when nothing would read it. No
non-geometric delay enters the time factor.

The choice can be large. For one source on three antennas (baselines of 104 m,
1.04 km and 1.08 km), one 1 MHz channel at 150 MHz and ``Kd`` delays of 0, 300
and -200 ns, the geometric factor is above 0.9997 on every baseline, while the
run averaged over the channel (48 Gauss-Legendre frequencies) keeps 0.859, 0.942
and 0.651 of the amplitude. With ``Kd`` listed the factor agrees with that
average to 2.2e-14. With ``T`` listed (Saastamoinen delays, 300 m of height
difference) it agrees to 1.8e-15, where leaving ``T`` out misses by up to
1.2e-5.

``Z`` is first-order too, because :math:`1/\nu` curves across the channel. On the
same array, with 1 TECU/km to the east, listing it brings the largest error from
1.3e-3 down to 1.5e-4, nearly all of it a phase. ``Z``'s Faraday rotation is not
a delay and its change across the channel is not averaged.

Delays that differ between the feeds
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``T``, the delay of ``Z`` and a ``Kd`` with equal feeds delay both feeds of an
antenna alike, and then ``Q`` is the one real factor above. Three cases are
different:

* ``X`` delays one feed relative to the other.
* A ``Kd`` whose two feeds differ. This includes ``Kd.scatter``, which draws each
  feed separately.
* ``Rc`` is a direct signal plus a delayed copy, not one delay.

With any of them listed, ``Q`` has one factor for each product of a feed
:math:`i` of antenna :math:`p` and a feed :math:`j` of antenna :math:`q`. ``Rc``,
``Kd`` and ``X`` are diagonal in the native feeds and stand next to each other in
the chain. A feed's response is therefore a sum of signal paths
:math:`c\,e^{-2\pi i \nu \tau}`: one path, or two with ``Rc``. The product of two
such sums has a phase linear in frequency in every term, so its average over the
channel is exact:

.. math::

   F_{ij}(\mathbf{s}) = \sum_{k,l} c_{pik}\, c^{*}_{qjl}\,
       \operatorname{sinc}\bigl(\pi \Delta\nu\,
       (\tau_\mathrm{res}(\mathbf{s}) + \tau_{pik} - \tau_{qjl})\bigr)

Here :math:`c` is the share of a path in the feed's own response at the channel
centre (the shares of a feed add up to 1), and :math:`\tau_\mathrm{res}` keeps the
listed delays that both feeds share. Without ``Rc`` every :math:`c` is 1. For
``X``, feed 1 is *early* by ``delay_s``, because ``X`` has a positive exponent.

The place where :math:`F` acts is fixed by the chain:

* ``D``, ``C``, ``E``, ``P`` and the sky mix feeds on the sky side of the delays.
  They keep their channel-centre values, and :math:`F` multiplies what comes out
  of them.
* ``G`` and ``B`` are diagonal, so they commute with :math:`F`.
* ``H`` mixes the feeds *after* the delays. No factor on the reported
  correlations is equal to :math:`F` when ``H`` is not the identity, so RadioSim
  applies :math:`F` to the native products and ``H`` to the result.
* :math:`F` depends on the direction, so it multiplies each source inside the
  sum, in the compiled kernel.

Measured on the three antennas above against the same run without ``Q`` averaged
over 64 Gauss-Legendre frequencies of the channel, as the largest error over all
baselines and all four products, divided by the largest averaged visibility:

.. list-table::
   :header-rows: 1
   :widths: 46 18 18 18

   * - Delays, channel at 150 MHz
     - listed, 1 MHz
     - listed, 4 MHz
     - ``[]``, 1 MHz
   * - ``Kd`` 300 ns on one feed of one antenna
     - 1.3e-14
     - 2.2e-15
     - 0.12
   * - ``X`` 200 ns on one antenna
     - 5.3e-15
     - 1.5e-15
     - 0.07
   * - ``Rc``, amplitude 0.1 and 1 µs on every feed
     - 3.4e-15
     - 3.6e-15
     - 0.20
   * - All three, amplitudes up to 0.9, with ``G``, ``D`` and linear receptors
       reported as circular
     - 5.1e-15
     - 6.6e-15
     - 0.72
   * - The same with ``T`` and ``Z``
     - 4.3e-5
     - 4.6e-4
     - 0.72

The last row is ``Z``'s curvature again, not the per-product factor.

The fringe rate
~~~~~~~~~~~~~~~

RadioSim's baselines are constant local ENU vectors and its phase centre is the
**fixed zenith**, so the entire time dependence of the phase is the motion of
the apparent direction :math:`\mathbf{s}` in ENU, and in cycles per second
:math:`\nu_f = (u, v, w)\cdot \dot{\mathbf{s}}`. ``Q`` uses the motion the
solvers' own directions follow (Astropy ``AltAz``, pressure 0, the pinned IERS
table):

.. math::

   \dot{\mathbf{s}} = \boldsymbol{\Omega} \times \mathbf{s}
       + \dot{\boldsymbol{\beta}}
       - (\dot{\boldsymbol{\beta}}\cdot\mathbf{s})\,\mathbf{s}

:math:`\boldsymbol{\Omega}` is the angular velocity of the GCRS-to-ENU rotation
(ERFA's ``c2t06a`` followed by the site's geodetic ENU basis), so it turns
about the Celestial Intermediate Pole at the Earth-rotation-angle rate, polar
motion and the precession-nutation rate included;
:math:`\dot{\boldsymbol{\beta}}` is the drift of the observer's velocity over
:math:`c` (Earth's barycentric velocity from ``epv00`` plus the site's
rotation), which is what moves the velocity aberration. Both are evaluated once
per sample on the host, by central differences of 1 s and 2 s combined by
Richardson extrapolation (:func:`radiosim.core.jones.baseline_errors.apparent_sky_motion_enu`).
The first term alone, about the geodetic site pole
:math:`(0, \cos\varphi, \sin\varphi)` at a fixed rate, with :math:`\varphi` the
**geodetic** (WGS84) latitude of the site, gives the textbook
:math:`\omega_E \cos\delta \cos H` on an East-West baseline.

Until this release ``Q`` used that rigid rotation at a fixed
:math:`7.2921150 \times 10^{-5}` rad/s. Against a 4th-order central
difference of Astropy's directions (376 to 380 sources above 20 deg altitude on
each of 2025-01-01T00:00, 2025-06-15T13:30 and 2026-03-01T06:00 UTC, latitude
-30.72 deg) it was off by up to 3.4e-6 of :math:`\omega` in
:math:`|\dot{\mathbf{s}}|`. Polar motion was the largest part (the CIP sits 1.6e-6
to 2.2e-6 rad from the geodetic pole on those dates), diurnal aberration the
next (:math:`|\boldsymbol{\beta}| = 1.3 \times 10^{-6}` at that site), then the
annual-aberration drift (2.6e-7 to 2.8e-7) and precession and nutation together
(6.6e-8 to 9.5e-8). The rate
constant itself was 1.7e-8 to 2.6e-8 below the measured Earth-rotation-angle
rate, and the geodetic latitude was the right one: the fitted rotation axis sits
at -30.72151 deg, against -30.55 deg geocentric.

The law above does not differentiate the Sun's light deflection, and that sets
how closely it meets the same difference of Astropy's directions (about 6,550
sources above 20 deg altitude per date). On 2025-01-01T00:00, with the Sun below
the horizon, the largest error is 1.8e-10 of :math:`\omega`. On the other two
dates the Sun is up, and the largest error is 6.0e-10 for sources more than
30 deg from it, 1.4e-8 beyond 5 deg, and 4.9e-7 for the nearest source sampled,
0.8 deg away.

With a tracked ``visibility.phase_center`` the correlator removes
:math:`\mathbf{b}\cdot\mathbf{s}_0(t)` instead of the zenith term, and
:math:`\mathbf{s}_0` moves by the same law. Both envelopes are then evaluated on
the difference: :math:`\tau_\mathrm{res} = \mathbf{b}\cdot(\mathbf{s} -
\mathbf{s}_0)/c` and :math:`\nu_f = \mathbf{b}\cdot(\dot{\mathbf{s}} -
\dot{\mathbf{s}}_0)/\lambda`. A source at the tracked centre has both factors
exactly ``1``.

The time envelope is still the first-order (constant-rate) model
:math:`\operatorname{sinc}(\pi \Delta t\, \nu_f)`. Against the fringe averaged
over the integration at Astropy's positions (2001 instants, Simpson's rule) it
now agrees within that model's truncation floor: 1.4e-11 and 6.5e-11 (zenith
drift and a tracked centre, baselines of 9 km, 1 s, 150 MHz; floor 2.3e-10),
and 4.0e-9 and 4.9e-9 (0.9 km, 10 s; floor 2.3e-8). The rigid rotation missed
the same averages by 4.0e-7 to 5.3e-7.

Configuration
~~~~~~~~~~~~~

.. code-block:: yaml

   jones:
     Q:
       bandwidth_smearing: true
       time_smearing: true
       # required with bandwidth_smearing when Kd, X, Rc, T or Z carries a delay
       bandwidth_delay_terms: [Rc, Kd, X, T, Z]   # or any of them, or []

Both switches are required and neither has a default: which mechanism a run
models is a scientific decision, and a default would silently make it
RadioSim's. ``bandwidth_delay_terms`` is required for the same reason, whenever
it can change the run.

There is deliberately **no** ``channel_width_hz`` and **no**
``integration_time_s``. :math:`\Delta\nu` is the declared width of the channel
being computed — ``obs_frequency``'s ``channel_width`` on a grid, or the
matching entry of ``channel_widths_hz`` on an explicit array — and
:math:`\Delta t` is the declared integration time of the sample being computed.
Both are the same numbers the result cube and the summary report. A field here
would be a second, contradictable statement of something the observation
already fixes, and a run that smeared over a bandwidth different from the one it
publishes would be describing an instrument that does not exist.

That rule needs no special case for a **nonuniform** frequency grid: an explicit
frequency array carries a required per-channel width alongside its centres, so
each channel smears by its own declared width and never by the spacing to its
neighbour. A single-channel observation is accepted for the same reason.

What to expect
~~~~~~~~~~~~~~

* With one factor per baseline, :math:`Q \le 1` everywhere, and :math:`Q > 0` while the smearing argument is
  below the first zero of the sinc. Beyond that the top-hat average changes
  sign, and RadioSim keeps the sign rather than clamping it, because a clamp
  would report a decorrelation no average produces.
* With one factor per baseline, the bandwidth factor is exactly ``1`` on any
  zero-length baseline, and at the phase centre when no other delay is listed,
  because ``sinc(0)`` is exactly ``1``. Autocorrelations are therefore
  bit-identical with ``Q`` enabled.
* With a factor per product, autocorrelations change too, and should: ``X`` and
  unequal ``Kd`` feeds smear the cross hands of one antenna, and ``Rc`` changes
  all its products. With ``Rc`` the factor can also exceed ``1``, because it is
  relative to the ripple's value at the channel centre. A reflection of amplitude
  0.6 and 1 µs whose minimum falls on the centre of a 1 MHz channel gives
  :math:`(1 + 0.6^2)/(1 - 0.6)^2 = 8.5` on an autocorrelation: the channel holds
  the whole ripple, not only its minimum.
* Under zenith drift the **time** factor is near ``1`` at the phase centre
  only for a baseline with no East-West component (4.6e-12 below it for 900
  wavelengths and 10 s; not exactly ``1``, since the CIP is not the geodetic
  pole): a source at the zenith still drifts through it during an integration
  and decorrelates by about
  :math:`\operatorname{sinc}(\pi \Delta t\, \omega_E u \cos\varphi)`, with
  :math:`\varphi` the geodetic latitude. That
  is what a drift-scan correlator does. With a tracked phase centre the time
  factor is exactly ``1`` at the centre on every baseline.
* With one factor per baseline, smearing reduces the amplitude of a source's
  contribution and leaves its phase alone (``Rc`` listed changes both). A visibility summed over *several* sources that decorrelate by
  different amounts does move in phase, which is the arithmetic of an average
  rather than a property of ``Q``.
* With the geometric delay alone, decorrelation grows with baseline length and
  with distance from the phase centre until the first zero of the sinc.

Rejections
~~~~~~~~~~

* A ``Q`` with both switches ``false`` is rejected: an envelope of ones is
  indistinguishable from no term.
* A missing ``bandwidth_delay_terms`` when ``bandwidth_smearing`` is on and
  another term carries a delay; a present one when nothing would read it.
* A listed term that is not configured or carries no delay, and a repeated term.


Rejections at a glance
----------------------

Every message below is raised before any beam is loaded, any sky is fetched, or
any solver work happens, with two named exceptions: the low-elevation guards on
``T`` and ``Z``, whose condition is about *directions* and therefore cannot be
decided until a solver has resolved one.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Term
     - Rejected
   * - any
     - A term whose resolved parameters make it exactly the identity.
   * - any with ``per_antenna``
     - An unknown antenna number, a repeated ``(antenna, feed)`` pair, or a feed
       index outside ``{0, 1}``.
   * - ``Rc``
     - An amplitude outside ``0 < |A| < 1``.
   * - ``B``
     - Tabulated nodes that do not span every observed channel.
   * - ``P``
     - A mount type the receptor frame does not model.
   * - ``T``, ``Z``
     - A negative opacity or a negative electron column; a direction below
       ``minimum_elevation_deg``.
   * - ``M``
     - A baseline outside the resolved selection; a repeated baseline; a complex
       parallel-hand factor on an autocorrelation.
   * - ``Q``
     - Both smearing kinds disabled; ``bandwidth_delay_terms`` missing when
       another term carries a delay, present when nothing reads it, or naming a
       term that carries none.


Where the record goes
---------------------

An enabled Jones term is recorded everywhere the run is recorded:

* ``scientific_sha256`` changes. Two runs differing in any single Jones
  parameter have different fingerprints; two runs with ``jones:`` absent on
  the same current source have the same fingerprint. Historical fingerprints
  remain versioned evidence, not compatibility promises across scientific
  corrections.
* HDF5 results gain a ``jones/`` group with the enabled optional terms, the composed
  chain order, each term's resolved parameters, the resolved mount types, and
  ``jones_sha256``. The group is written only when an optional Jones or baseline
  term was enabled; solver-owned ``H``, ``C``, and ``E`` are represented
  elsewhere.
* The summary JSON gains a bounded ``jones`` block. A run that enabled no
  optional term reports empty lists and a ``null`` digest rather than omitting
  the block, so "no optional terms" is distinguishable from "an older summary".
* Measurement Set and UVFITS output is **unchanged**. A corrupted visibility is
  still a visibility; RadioSim does not write calibration tables.
* Observability plots are unchanged. They evaluate beams, not chains.


How these terms are validated
-----------------------------

Every term on this page carries three kinds of evidence, and it is worth
knowing which claim rests on which.

**Analytic invariants, in the gate.** Each term has at least one test that
computes the reference value from the published closed form *written out in the
test body*, not by calling the production function — a test that calls the code
it is testing is a tautology. ``Z``'s dispersive phase is checked against
``K TEC / nu^2`` metres (TMS eq. 13.128) with ``K`` from CODATA, with the phase-advance sign derived from ``n < 1``, a positive group
delay, and the refraction of a source toward higher TEC through ``Simulator.run``;
``D``'s ``ixr`` kind against the singular-value IXR of Carozzi & Woan (2011)
and its unpolarized cross-hand response; ``T``'s zenith hydrostatic delay and
mapping function against Saastamoinen (1972) and Niell (1996); ``Q``'s decorrelation against Bridle &
Schwab (1999); ``P``'s angle against an independent astropy derivation from
``AltAz``, ``EarthLocation`` and sidereal time over a dense
``(H, dec, latitude)`` grid, to ``1e-10`` rad; ``M`` against closure-phase
algebra; and ``D``, ``G``, ``B``, ``X``, ``Kd`` and ``Rc`` elementwise against
the closed forms on this page.

**Backend parity and effect, in the gate.** Every term has a case proving the
Dask backend is bit-identical to NumPy and JAX-CPU agrees within ``rtol=1e-12``,
and a case proving that enabling the term actually changes the visibilities.
Every declared capability flag (``is_diagonal``, ``is_scalar``, ``is_unitary``)
is verified numerically over a parameter sweep, with a negative case proving the
flag is not vacuous.

**An optional comparison against another simulator.** A comparison of the
forward model against ``pyuvsim 1.4.0`` is available in an optional ``crossval``
pixi environment. A weekly workflow runs it, outside the gate (see
"Cross-Validation Runs" in :doc:`../contributing`), and no agreement with
``pyuvsim`` is claimed here:

.. code-block:: bash

   pixi install --locked -e crossval
   pixi run -e crossval crossval

**Further reference simulators, one optional environment each.** Each module
in ``tests/crossvalidation/`` builds one small case in RadioSim and in one
reference code, applies the convention mapping explicitly in code, and bounds
the residual by a floor derived for that case (the module docstring states
the mapping and the bound). None of these environments is part of
``default``, no gate builds them, and every module skips at import where its
simulator is absent. Every reference-side ``astropy`` transform uses the
Earth-orientation table RadioSim pins (see :doc:`earth_orientation`).

.. code-block:: bash

   pixi run -e crossval-matvis crossval-matvis
   pixi run -e crossval-fftvis crossval-fftvis
   pixi run -e crossval-africanus crossval-africanus
   pixi run -e crossval-ehtim crossval-ehtim
   pixi run -e crossval-herasim crossval-herasim
   pixi run -e crossval-casa crossval-casa
   pixi run -e crossval-oskar crossval-oskar-build   # OSKAR is built from source
   pixi run -e crossval-oskar crossval-oskar

Measured on an Apple M1 Max (osx-arm64), 2026-12-11. "Headline" is
``max|ours - theirs| / max|theirs|`` over the cube after the mapping; "floor"
is the bound's unit before its multiple, which is ten, or one where the floor is
already a first-order worst case (eht-imaging, hera_sim) (``rho64`` is the
float64 floor ``u (2 pi |b|max / lambda + log2 N) S1 / max|V|``).  Every
module also passes on linux-64 (AMD Ryzen 9 5900X), with headlines at most 1.5
times those below.

.. list-table::
   :header-rows: 1

   * - Reference
     - Case
     - Mapping
     - Headline
     - Floor
   * - matvis 1.3.3
     - 7 antennas to 115 m, 40 sources, Airy 14 m, Stokes I
     - ``conj(V) exp(+2 pi i w nu / c)``
     - 1.1e-14
     - 1.3e-13
   * - fftvis 1.1.2
     - same case, NUFFT ``eps = 1e-13``
     - as matvis
     - 3.6e-14
     - 2.8e-13 (with ``eps S1``)
   * - codex-africanus 0.4.5
     - 30 full-Stokes sources; linear and circular, ``celestial``; linear, ``az_za``
     - factor 2, X = North swap, feed angle ``-chi`` or ``psi - chi``, ``chi``
       in closed form
     - 2.0e-14 to 2.1e-14
     - 2.4e-13 to 2.5e-13 (plus 2e-15 for the angle)
   * - eht-imaging 1.3.2
     - circular; alt-az, Nasmyth, equatorial; feed rotation, D, G
     - D and G unchanged; ``fr_off = feed_rotation_deg``; gain draw made
       deterministic
     - 5.1e-16
     - 1.4e-14 (worst case, multiple 1)
   * - hera_sim 4.3.1
     - G, B, Kd, Rc on a polarized sky
     - ``value_convention: pyuvdata``; ``Rc`` phase negated
     - 4.9e-16
     - 2.9e-14 (largest element's worst case, multiple 1; every element is
       within its own)
   * - OSKAR 2.12.3-dev (a31fa3e)
     - 4 stations to 1.4 km, 20 sources, isotropic, Stokes I
     - ``V_OSKAR = 2 V``
     - 8.4e-13
     - 1.5e-12
   * - CASA casatools 6.8.0.3
     - ``corrupt`` of the MS with one caltable per term: G, B, K, Dfgen, Xf
     - unchanged; ``K`` and ``Xf`` as in the CASA mapping table on this page
     - 9.6e-8 to 1.6e-7
     - bound ``20 * 2**-24`` (complex64 ``DATA``)
   * - CASA casatools 6.8.0.3
     - ``corrupt`` with ``parang``: circular receptors on ``ALT-AZ`` against
       ``az_za``, one source at the field, latitude 0
     - CASA's per-antenna angle (its ``measures`` tool) transferred onto
       RadioSim's site-wide one
     - 1.6e-7
     - bound ``20 * 2**-24``

Each module also runs at least one control with a mapping step left out
(no conjugate, no factor 2, the opposite sign of a phase, swapped feeds or
leakages), and asserts that it fails. Not brought in: PySM3 (already a
``default`` dependency, but its comparison needs network data) and croissant
(its own rotation about the FK5 pole dominates the residual at 2e-3).

The polarized pyuvsim comparison keeps the fringe mapping's ``w`` term and
takes its frame-transport angle in closed form; its linear-polarization
residual is 2.6e-14 against ten times a derived floor of 1.7e-13.

**Closed-form oracles** (``test_closed_form_oracles.py``, in the ``crossval``
environment) cover effects no reference simulator here expresses, each with an
oracle that shares no code with RadioSim: beam squint against Uson and
Cotton's two displaced Airy hands (2.1e-14 against 4.1e-12); the ``Q`` time
envelope against the fringe averaged at astropy's positions (7.0e-11 against
3.5e-9, on a 9 km array with 1 s integrations); and the open-waveguide H-plane
factor against a quadrature of the TE10 aperture (8e-16 on a 41-point grid,
7.3e-15 at 1e-3 from its removable singularity and 4.4e-16 at 1e-6 to 1e-13
from it; bound 1.8e-14).  The last two found defects, both since fixed: a
fringe rate up to 1.1e-6 relative off, which left the envelope 3.2e-7 from the
averaged fringe, and a formula that cancelled next to
``2 b sin(theta) / lambda = 1`` (4.5e-5 at 1e-12).  The E-plane ``cos(theta)``
and the symmetrisation ``sqrt(|E| |H|)`` are modelling choices that no
external reference expresses.
