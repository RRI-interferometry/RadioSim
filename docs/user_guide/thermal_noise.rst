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
sample. ``P`` is the power of one receptor. This variance holds under every
``noise.model``; how it splits between the real and imaginary parts, and what is
correlated with what, is the model's choice (see `Noise models`_). Both widths come from the run's own grids, the same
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
  ``A_e * Omega_A = lambda^2`` for that beam, which
  ``effective_area_m2: from_beam_solid_angle`` makes true by construction (see
  `Effective area from the beam`_). A point-source sky gives an
  autocorrelation far below the real sky temperature; add a diffuse component
  for realistic levels.
- ``sky_temperature: excluded``: ``P_pa = SEFD/2``, the receiver only.

Baseline ``pq`` uses both antennas' powers, and correlation ``ab`` uses the
power of receptor ``a`` of antenna ``p`` and receptor ``b`` of antenna ``q``, so
antennas and receptors with different skies or receivers are handled exactly.

When the sky is included and the baseline selection does not publish an
autocorrelation the noise needs (``correlations: cross``, or a length filter
that drops the autos), RadioSim solves those autocorrelations itself, with the
same solver, backend and inputs, and does not publish them. A ``jones: M``
closure error is left out of that solve: it is set per published baseline and
has no entry for an autocorrelation. The noise record lists the antennas as
``internal_autocorrelation_antennas``.

Noise models
------------

``model`` is required. With ``R`` the total coherence between receptors, the
noise a correlator puts on products ``ij`` and ``kl`` has, for Gaussian signals
and many samples,

.. code-block:: text

   E[n_ij n_kl*] = R_ik R_jl* / N        E[n_ij n_kl] = R_il R_jk* / N

``R`` is the run's noiseless visibilities, plus each antenna's receiver power on
its own 2x2 block. Setting ``kl = ij`` gives the variance above and the
strong-source term ``E[n_ij^2] = V_ij^2 / N``, which splits it unevenly:
``Var(Re) = (P_i P_j + Re V_ij^2) / 2N`` and
``Var(Im) = (P_i P_j - Re V_ij^2) / 2N``. A bright source at the phase centre
makes the real part noisier and the imaginary part quieter.

.. list-table::
   :header-rows: 1

   * - ``model``
     - Four products of one baseline
     - Strong-source term
     - Two different baselines
   * - ``independent``
     - independent
     - no; the parts are equal
     - independent
   * - ``baseline_covariance``
     - both moments above
     - yes
     - independent, also when they share an antenna
   * - ``array_covariance``
     - both moments above
     - yes
     - both moments above, for every two baselines, with or without a shared
       antenna

Different times and different channels are independent under all three.

- ``independent`` is right when the receiver and the sky's own unpolarized power
  dominate every visibility. It is what OSKAR, WODEN and hera_sim draw.
- ``baseline_covariance`` gives each baseline the statistics it has alone. An
  average over baselines does not: the self-noise of a bright source is common
  to all of them and does not average down, and this model makes it do so.
- ``array_covariance`` has no such limit. It needs the visibility of every pair
  of the instrument's antennas. Pairs the selection does not publish are solved
  internally, like the autocorrelations, so the noise on a baseline does not
  depend on the selection; the price is a solve over all pairs.

All three have the same ``noise_sigma``. With ``sky_temperature: excluded`` the
sky is in neither the powers nor the covariance. On antennas reported in their
own basis the two correlated models then draw the independent model's noise, to
rounding.

The correlated models also take two different receptor values on an antenna
reported in another basis, which ``independent`` refuses. The receiver power is
then ``H diag(SEFD_a/2) H^H``, so the four products are correlated by the
receiver alone and a published autocorrelation carries a bias on its cross hands
too, ``(SEFD_y - SEFD_x) / 4`` for linear antennas reported as R and L.

How it is drawn: ``n = L W L^H / sqrt(N)``, with ``L`` the Cholesky factor of
``R`` and ``W`` Hermitian with unit normals, the same draws the independent model
uses. ``baseline_covariance`` factors the 4x4 coherence of each baseline and
takes four more normals from counters nothing else uses; ``array_covariance``
factors the coherence of the whole array.

Limits:

- The draws are Gaussian: the limit of many samples ``N``. The skewness a
  correlator has at small ``N`` is not drawn.
- ``R`` is taken as constant within one integration and channel.
- A ``jones: M`` closure error is the correlator's and not the voltages', so the
  correlated models leave it out of ``R`` and solve the pairs they use again
  without it. The independent model uses the published autocorrelations, ``M``
  included.
- ``R`` must be positive definite in float64. A visibility above what its two
  powers allow, or a receiver power lost in the rounding of the sky power, is
  refused with ``noise_coherence_not_positive``.

Checked with 200 000 cells per case, three antennas, a polarized sky comparable to
the receiver and six different SEFDs: both moments of all 24 x 24 pairs of
products agree with the formulas above to 2.8 standard errors (the test allows
5.5), for both models
and for a linear and a circular reported basis. The formulas themselves agree
with 200 000 correlations of 64 drawn voltage samples to 2.9 standard errors.

Cost for one time and channel with all pairs published, on an M1 Max: 0.03 s at
64 antennas and 2 to 3.5 s at 350 for ``array_covariance``, which grows as the
cube of the antenna count. ``baseline_covariance`` is linear in the baselines
and took 2 to 3.3 times as long as ``independent``
from 10 to 350 antennas.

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

(The OSKAR generator takes two other values; see `Reproducing an OSKAR run`_.)

Both add the receiver-power bias ``SEFD_a/2`` of the hand's own receptor to
each published parallel-hand auto. The noiseless auto already holds the sky
part. The correlated models draw the whole 2x2 autocorrelation with the moments
above; it stays Hermitian.

The receiver
------------

Give exactly one of:

- ``sefd_per_receptor_jy``: the SEFD of one receptor in Jy. Never a Stokes I
  SEFD.
- ``t_rx_k`` with ``effective_area_m2``: the receiver temperature in K and the
  effective area in m^2. RadioSim uses ``SEFD = 2 k_B T_rx / A_e``.
  ``effective_area_m2: from_beam_solid_angle`` derives the area from the run's
  own beam instead (see `Effective area from the beam`_).

Each quantity is a number, a receptor pair, an inline table, or a CSV file:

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

Separate receptors
^^^^^^^^^^^^^^^^^^

A number, a frequency table, or a file row with no receptor column is shared by
both receptors of an antenna. To give the two receptors their own values, use a
receptor pair keyed by feed letter: ``x`` and ``y`` for a linear antenna, ``r``
and ``l`` for a circular one. A pair always gives both receptors, so for each
antenna the value is either shared or given per receptor, never half of each.
A per-antenna entry replaces the default whole, so the two forms may differ
from antenna to antenna:

.. code-block:: yaml

   receiver:
     sefd_per_receptor_jy:
       default: 400.0
       antennas:
         3: {x: 380.0, y: 455.0}
         5:
           x: 410.0
           y:
             frequencies_hz: [1.0e+8, 2.0e+8]
             values: [470.0, 455.0]
       interpolation: linear

.. code-block:: yaml

   receiver:
     sefd_per_receptor_jy: {x: 400.0, y: 430.0}

A pair at the top level holds numbers only; a pair with a frequency table goes
inside a table, which carries ``interpolation``. The letters must be the
antenna's own feeds: ``x`` and ``y`` on a circular antenna are refused. With
``t_rx_k`` and ``effective_area_m2`` each quantity takes either form, and the
SEFD of each receptor is ``2 k_B T_rx,a / A_e,a``.

A file names the receptor in a fourth column, ``x``, ``y``, ``r``, ``l``, or
``*`` for both. One antenna uses either ``*`` rows or rows for both receptors
of one pair, never both forms and never one receptor alone:

.. code-block:: text

   antenna_number,receptor,frequency_hz,value
   *,*,*,400
   3,x,1.0e8,380
   3,x,2.0e8,390
   3,y,*,455

Two different values on one antenna need the run to report that antenna in its
own basis (a linear antenna with ``output_basis`` linear, a circular one with
circular), or a correlated ``model``. Reported in the other basis, every
correlation mixes both receptors and the noise of the four products becomes
correlated. ``baseline_covariance`` and ``array_covariance`` draw that; the
independent model does not, and refuses the run with
``noise_receptor_values_basis_transform``. Equal values pass.

The record keeps 2-D ``(antenna, channel)`` lists when every antenna shares one
value, as before. When any antenna has a pair, it holds 3-D
``(antenna, channel, receptor)`` lists in feed order, ``receptor_values:
per_receptor`` and ``receptor_feeds``.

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

Effective area from the beam
----------------------------

``effective_area_m2: from_beam_solid_angle`` (with ``t_rx_k``) takes the area
of every antenna, receptor and channel from the beam the run itself uses:

.. code-block:: text

   A_a = lambda^2 / Omega_a        Omega_a = integral of P_a(s) dOmega
   P_a(s) = sum_j |(C E)_aj(s)|^2

``E`` is the antenna's beam Jones matrix as the solver evaluates it and ``C``
its receptor matrix, composed as the chain composes them, so ``P_a`` is the
power receptor ``a`` takes from unit unpolarized brightness (both incident
polarizations summed). For a scalar beam ``E = e I2`` this is ``|e|^2`` for
both receptors; for the short dipole and full-efield beams each receptor has
its own pattern.

Which beam and why:

- The integral runs over the visible hemisphere, the sky the run's own
  autocorrelations integrate. A uniform sky of temperature ``T`` then gives
  the parallel-hand auto ``k T / A_a`` in the ``sum`` convention, so the
  receiver power ``k T_rx / A_a`` and the sky power from
  ``sky_temperature: run_autocorrelations`` are on one scale.
- Blockage, support legs, illumination tapers, squint, offset reflectors,
  pointing offsets and full-efield responses all enter through the pattern. A
  pointing offset, squint or offset reflector makes the beam zero below the
  horizon of the frame it is sampled in (the pointed beam's, each native feed's
  or each circular hand's), a great circle tilted against the true horizon; the
  integral is split along it (below).
- The pattern is composed with the antenna's own receptor matrix ``C``,
  general feed pairs included. A single-feed antenna has the area of its one
  receptor, and takes shared receiver values only: a receptor pair is refused,
  because the value for the absent feed would never be read.
- The Ruze surface-error factor is divided out. RadioSim applies Ruze as a
  uniform scale ``eta_s`` on the power pattern and keeps none of the scattered
  power, so the run's flux scale is that of the smooth surface. The area that
  scale needs is the smooth-surface one, and the signal still carries
  ``eta_s``, so the signal-to-noise ratio carries the Ruze loss once.
- The area scales inversely with the pattern: a pattern lowered by a factor
  ``g`` everywhere gives ``g`` times the solid angle and ``1 / g`` times the
  area. A pattern peaking at 1 gives the textbook ``lambda^2 / Omega_A``.
- ``beams.aperture_physics`` (blockage, support legs, a Zernike surface)
  needs a choice, ``noise.receiver.aperture_physics``; see
  `Aperture physics`_.
- The beam is fixed to the ground, so the area does not depend on time.

The integral is a product rule on the hemisphere: Gauss-Legendre in zenith
angle (8 nodes per panel, panels half the beam's feature scale ``lambda/D``
wide) and the periodic trapezoid in azimuth (at least four points per feature
scale of arc). It doubles the azimuth count and the panel count separately
and accepts when each doubling changes both receptors' integrals by at most a
relative ``1e-10``; it refuses with ``noise_beam_area_unconverged`` after six
rounds. The record names the method, the tolerance and the largest observed
change.

A pointed, squinted or offset-reflector beam is cut along each sampled frame's horizon, and a
rule that does not follow the cut converges only as fast as the jump it
straddles allows: before this was handled, a 14 m dish pointed 1 degree off
the zenith stalled near ``1e-8`` and was refused. For such a beam the rule is
iterated instead: azimuth outside, Gauss-Legendre panels no wider than half
the feature scale and split at every azimuth where two cuts cross or a cut
meets the horizon; zenith angle inside, along each meridian, split at the
exact angle where the meridian crosses each cut. Every piece then carries a
smooth integrand and the same doubling test applies. A zenith-pointed beam
without squint or an offset reflector keeps the first rule, and its areas are unchanged.

Checks against independent values:

- Short dipole: the receptor pattern ``1 - sin^2(za) cos^2(az)`` integrates to
  ``4 pi / 3``, so ``A = 3 lambda^2 / (4 pi)``. Measured: relative
  ``1.6e-15`` at 150 MHz.
- Circular aperture, against the same hemisphere integral computed with
  QUADPACK and SciPy's Bessel functions: relative ``1.1e-13`` at most, for a
  uniform and a 10 dB Gaussian taper on a 14 m dish at 100 and 600 MHz.
- Circular aperture, against the small-angle closed form ``A = eta A_geo``
  (``eta = 1`` uniform, ``(2/alpha) tanh(alpha/2)`` for a truncated Gaussian
  ``exp(-alpha rho^2)``): the closed form integrates the infinite plane rather
  than the hemisphere, so the two differ by a term of order ``lambda / D``.
  Measured over ``D / lambda`` from 4.7 to 65: at most ``0.032 lambda / D``,
  for example ``-2.9e-3`` (uniform) and ``-6.7e-3`` (Gaussian) at
  ``D / lambda = 4.7``.
- Pointed and squinted circular apertures (uniform, 14 m, 300 MHz), against a
  QUADPACK integral in the beam's own frame, where the true horizon cuts each
  ring to an arc of closed-form length: relative ``4.7e-15`` at most, for
  pointing offsets of (0.3, -1) and (20, -50) degrees in azimuth and
  elevation, squints of 1 and 4 degrees on circular receptors, and a 4 degree
  squint on a beam pointed 30 degrees off the zenith; ``2.2e-14`` for the
  4 degree squint at 150 MHz. Each converged in 1 to 3.5 s.

Cost: the rule resolves the whole hemisphere at the beam's feature scale, so
it grows as ``(D / lambda)^2`` per distinct antenna response and channel.
Antennas with identical responses share one integral. A 14 m dish took 0.3 to
0.5 s per channel at ``D / lambda = 28`` and 1.5 to 2.5 s at 65 on an M1 Max
(uniform and 10 dB Gaussian taper). Evaluating a pattern with aperture
physics is far slower: at ``D / lambda = 4.7`` (100 MHz) the same dish took
1311 s for one channel with a 0.2 central blockage and 1860 s with a Zernike
defocus, against 0.01 s without either.
``aperture_physics: divided_out`` integrates the unmodified aperture and so
costs the plain dish's time.

Aperture physics
^^^^^^^^^^^^^^^^

RadioSim normalizes a beam with ``beams.aperture_physics`` to the unmodified
ideal aperture (``unmodified_ideal_aperture_v1``) and keeps none of the power
the block removes or scatters. The pattern then lies below the ideal one, and
two areas follow from it, each right for one purpose. The choice is
``noise.receiver.aperture_physics``. It is required when ``beams`` carries the
block and refused otherwise.

- ``in_pattern``: ``lambda^2 / Omega`` of the modified pattern. The run's own
  autocorrelation of a uniform sky and the receiver power stay on one scale.
  A point source's signal-to-noise ratio is off by the factor
  ``Omega_ideal / Omega_modified``.
- ``divided_out``: ``lambda^2 / Omega`` of the unmodified ideal aperture, the
  pattern's own normalization, as for the Ruze factor. A point source's
  signal-to-noise ratio carries the aperture loss once, through the signal's
  lower peak. The sky autocorrelation is off against the receiver by the
  same factor.

The two readings differ by ``Omega_ideal / Omega_modified``. Measured on a
14 m uniform dish at 100 MHz (``D / lambda = 4.7``):

- A central blockage of diameter ratio 0.2 removes power. The peak power is
  ``0.9216 = (1 - 0.04)^2``, and the ``in_pattern`` area is 1.0454 times the
  ``divided_out`` one. The unblocked area fraction alone predicts
  ``1 / 0.96 = 1.042``; the rest is the hemisphere. ``in_pattern`` therefore
  puts a point source's signal-to-noise ratio 4.5 % high. With two 0.5 m
  support legs as well, review measured 10.9 %.
- A Zernike surface only redistributes power. A defocus (``n = 2, m = 0``)
  with a 0.15 m coefficient drops the peak power to 0.662, and the
  ``in_pattern`` area is 0.9786 times the ``divided_out`` one. The defocused
  beam is broader and puts more of its power in the visible hemisphere, so
  here ``in_pattern`` puts the signal-to-noise ratio 2.1 % low.

The record carries the choice as ``beam_area_quadrature.aperture_physics``.

The generator
-------------

``generator`` is required and has two values. This section describes
RadioSim's own; the other one is in `Reproducing an OSKAR run`_.

``generator: radiosim.philox4x32-10.box-muller.v1`` is Philox4x32-10 with
RadioSim's own float64 Box-Muller. The key comes from ``seed``. Each draw is
counted by ``(time index, channel index, antenna p, antenna q, correlation
product)``, so a draw depends only on its own cell. The noise does not change
with the backend, the worker count, the time partition, or which other
baselines the selection holds. With ``sky_temperature: excluded`` the noise is
bit-identical across NumPy, JAX and Dask. With the sky included it follows the
noiseless autocorrelations, which agree to the existing backend parity
(``rtol = 1e-12`` for JAX on CPU).

Reproducing an OSKAR run
------------------------

``generator: oskar.philox4x32-10.box-muller.v1`` draws the noise that an OSKAR
run with the same seed adds, so the two noisy cubes can be subtracted. It
follows OSKAR 2.12.3-dev (commit ``a31fa3eb``) with ``pol_mode Full``: OSKAR's
key, counters, Box-Muller and scaling.

.. code-block:: yaml

   noise:
     seed: 1                              # interferometer/noise/seed
     generator: oskar.philox4x32-10.box-muller.v1
     model: independent
     receiver:
       sefd_per_receptor_jy: 400.0        # OSKAR's rms * sqrt(2 dnu tau)
     sky_temperature: excluded
     autocorrelations: oskar_noise_only   # or oskar_noise_and_bias
     store_noiseless: true
     weights_export: sample_count

To match a run:

- OSKAR's noise input is the rms of one real part, in Jy, in the ``avg``
  convention. Give ``sefd_per_receptor_jy = rms * sqrt(2 dnu tau)``, with
  ``dnu`` RadioSim's noise bandwidth (the channel width, times
  ``bandwidth_factor``) and ``tau`` its integration time. A value per antenna or
  channel goes in a receiver table.
- OSKAR's visibilities are twice RadioSim's: subtract
  ``2 * result.visibilities`` from the OSKAR ``.vis`` values, or halve those. Use
  the result's cube, not an exported file: UVFITS and Measurement Set files
  store the conjugate.
- OSKAR numbers its stations in the order of the layout. Here station ``k`` is
  the ``k``-th antenna in increasing antenna number, over the whole instrument,
  so list the OSKAR stations in that order. A baseline keeps its noise when the
  selection drops others.
- Time and channel indices count from the start of the run, so both runs need
  the same first time, first channel and number of channels. OSKAR's block sizes
  do not matter.
- The four products are matched by label: OSKAR's XX is RadioSim's XX.

``autocorrelations`` takes one of two values, because OSKAR writes either:

- ``oskar_noise_and_bias``: noise and OSKAR's mean, for a run that is not a drift
  scan and sets ``channel_bandwidth_hz`` and ``time_average_sec`` to ``dnu`` and
  ``tau``. The mean is ``sqrt(2) * SEFD/2`` here, ``sqrt(2)`` times the
  ``SEFD/2`` that ``noise_and_receiver_bias`` adds.
- ``oskar_noise_only``: noise without a mean. OSKAR ignores ``time_average_sec``
  in a drift scan, and a zero bandwidth or time average removes the mean too.

In both, XY and YX of an autocorrelation are two separate draws and not
conjugates of each other, and each has ``sqrt(2)`` times the sigma of the
radiometer equation. ``noise_sigma`` holds the sigma of what is drawn. OSKAR
itself refuses noise on a run with autocorrelations alone; a RadioSim run with
``correlations: auto`` gets the autocorrelations of OSKAR's ``Both`` run.

What agrees, against OSKAR built with Apple clang on macOS arm64, for four
stations with different rms, three channels and five times:

- The random integers are the same. The normals go through the C library's
  ``log``, ``sin`` and ``cos``. Of 1 000 000 normals, 1017 differed from
  OSKAR's, by at most 2 units in the last place, because that OSKAR build calls
  a combined sine-cosine routine.
- The noise in Jy of a double-precision OSKAR run agrees to 2 units in the last
  place in every real and imaginary part. Turning the rms into an SEFD and back
  costs part of that.
- A single-precision OSKAR run draws the same double-precision normals and
  rounds the rms and the sum to float32. It agrees to ``1.6e-7`` of the noise
  rms.

So this is not bit-for-bit equality. With another compiler or C library the last
digits may differ by another amount; no other platform was measured.

What OSKAR cannot represent is refused:

.. list-table::
   :header-rows: 1

   * - Code
     - Reason
   * - ``noise_oskar_model``
     - OSKAR draws every correlation alone: ``independent`` only
   * - ``noise_oskar_sky_temperature``
     - OSKAR's rms is fixed per station and channel and never includes the
       simulated sky: ``excluded`` only
   * - ``noise_oskar_autocorrelations``
     - the two values above only (and
       ``noise_autocorrelations_need_oskar_generator`` refuses them under
       RadioSim's generator)
   * - ``noise_oskar_seed``
     - the seed is below ``2**32``. OSKAR's settings file takes 1 to
       ``2**31 - 1``
   * - ``noise_oskar_receptor_basis``, ``noise_oskar_receptor_values``
     - linear receptors reported as linear, with one value for both receptors of
       an antenna
   * - ``noise_oskar_frequency_grid``, ``noise_oskar_sample_size``
     - evenly spaced channels, one channel width and one integration time
   * - ``noise_oskar_counter_range``
     - OSKAR counts time-channel slices and baselines in 31 bits

OSKAR's ``pol_mode Scalar`` uses another generator (Philox2x32) for Stokes I
alone and is not available.

The result
----------

- ``visibilities`` is the noisy cube. The noise is added in complex128 and the
  sum is rounded once to the result dtype.
- ``weights`` stays a sample count (1).
- ``noise_sigma`` is the ``(T, B, F, 4)`` standard deviation of the complex
  noise in Jy, ``sqrt(E|n|^2)``, zero where no noise was added. It is not the
  sigma of one real or imaginary part; see `Which sigma is where`_. Under a
  correlated model it is the marginal sigma of each product and says nothing
  about the correlations.
- ``noiseless_visibilities`` is the noiseless cube when
  ``store_noiseless: true``, and ``None`` when ``false``. The choice is
  required.
- ``noise`` is the noise record: generator, seed, model, the resolved
  receiver table, the two choices, ``bandwidth_factor``, the internal
  autocorrelation antennas, and ``noiseless_scientific_sha256``. A correlated
  model adds ``covariance``: the scheme, whether different baselines are
  correlated, and how many pairs were solved internally. The covariance matrix
  itself is not stored. It follows from the formulas in `Noise models`_ with the
  noiseless cube, the receiver and the sample count; a file can give it only when
  it stores the noiseless cube and publishes every pair the model uses.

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
cross-hand correlations of an autocorrelation, the independent model splits the
variance evenly between the parts, so ``sigma_part = noise_sigma / sqrt(2)``. A parallel-hand
autocorrelation is real: all its noise is in the real part, so
``sigma_part = noise_sigma``. Under ``avg`` both double in the file.

Under a correlated model the two parts of a product may differ. ``sigma_part`` is
then the root mean square of the two, which is what one ``SIGMA`` per product can
hold, and the ``statwt`` rule above. No Measurement Set or UVFITS column holds
the covariance between products.

m-mode
------

``mmode`` runs the same post-solve stage, and solves the pairs the noise needs but
the selection drops, as ``rime`` does: the autocorrelations, every pair of the
instrument under ``array_covariance``, and under a correlated model with ``jones.M``
the same pairs again without the closure error. That is a second complete m-mode
solve, with its own frame certificate and truncation gate, so it roughly doubles
the run time of a cross-only selection and can be refused where the published
pairs passed; the error then carries a note naming the internal pairs. The
published noiseless cube and its digest are those of the same run without
``noise:``. The internal powers carry the m-mode truncation deficit, like every
m-mode visibility.

A complete section
------------------

.. code-block:: yaml

   noise:
     seed: 20261208
     generator: radiosim.philox4x32-10.box-muller.v1
     model: independent   # or baseline_covariance, array_covariance
     receiver:
       sefd_per_receptor_jy: 400.0
     sky_temperature: run_autocorrelations
     autocorrelations: noise_and_receiver_bias
     store_noiseless: true
     weights_export: sample_count
