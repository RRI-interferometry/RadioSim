Jones Matrix Framework
======================

RadioSim exposes a Jones-term framework in which every exported term carries
real physics and says so. The high-level ``Simulator`` always applies geometric
phase (K, a separate per-baseline function), the private solver-owned E-Jones
primary beam — a scalar complex voltage on the diagonal, except when beam
squint is configured or a BeamFITS source authors the full-efield
literal, where it is generally full — and the
exported receptor configuration (C) and output basis transform (H). Nine
further exported Jones terms —
gain (G), bandpass (B), cable reflection (Rc), instrumental delay (Kd),
cross-hand phase and delay (X), polarization leakage (D), parallactic angle (P),
troposphere (T), and ionosphere (Z) — are applied when the ``jones:`` section
configures them; see :doc:`jones_terms` for each one's mathematics, units,
citation, and configuration. The per-antenna matrix chain contains the three
solver-owned factors ``H``, ``C``, and ``E`` plus any configured optional term;
K remains outside that chain.

Two further exported terms — ``M`` (per-baseline closure error) and ``Q`` (time
and bandwidth smearing) — are **not** ``JonesTerm`` at all: both are
``JonesBaselineTerm``, applied by Hadamard product to finished visibilities
rather than by matrix multiplication. They are implemented too. All thirteen
exported concrete terms (eleven ``JonesTerm`` classes plus ``M`` and ``Q``)
declare ``term_status: implemented``; none is an unconditional identity stub,
and no optional block may resolve to an identity Jones or baseline factor.
Parameter-dependent identity cases remain where an always-present physical
transform is genuinely neutral.

RIME context
------------

For baseline :math:`ij`, RadioSim uses the usual matrix form

.. math::

   V_{ij} = \sum_s J_i(\vec{s}) C_s J_j^H(\vec{s}).

Here :math:`C_s` is the source coherency (brightness) matrix. It is unrelated
to the receptor-configuration term named ``C`` below; the Jones-term letters and
the RIME symbols are separate namespaces.

The framework organizes geometric, beam, propagation, gain, bandpass,
polarization, and other terms. Only terms with implemented calculations and
scientific tests should be interpreted as changing simulated visibilities.

Current high-level effects
--------------------------

Geometric phase is calculated by the direct-sum visibility path. Primary beams
use the strict tagged configuration, for example:

.. code-block:: yaml

   beams:
     mode: analytic
     model:
       kind: circular_aperture
       taper:
         kind: gaussian
         edge_taper_db: 10.0

``analytic``, ``shared_fits``, ``per_antenna_fits``, and ``mixed`` all resolve
to one canonical per-antenna ``BeamSystem``. The point-source, HEALPix, and
observability paths use the same evaluator. Within the accepted scalar FITS
subset — a ``kind: fits`` source whose ``normalization`` is the default
``peak`` — the accepted scalar E-Jones response is a complex voltage on the
diagonal of a 2x2
matrix. It does not claim arbitrary cross-polarization or receptor coupling.

There are exactly two exceptions, and both compose ``E`` from the antenna's
**own resolved receptor matrix** rather than from anything the beam declares
for itself:

* ``beams.squint`` (:ref:`stage2-beam-squint`), accepted
  only on the ``analytic`` mode: the two native feeds sample the same scalar
  pattern at oppositely displaced directions, and the beam runtime composes
  :math:`E = C^\dagger D_b\,C` from those samples.
* ``normalization: uvbeam_peak_common_v1``
  (:ref:`stage3-full-efield`), accepted only on a ``kind: fits`` source: the
  file's complete complex ``data_array`` is converted by the frozen constant
  :math:`M = [[0, 1], [-1, 0]]` into the beam-frame mixed-sign tangent pair
  :math:`(-\hat{\mathbf e}_\theta, +\hat{\mathbf e}_{\mathrm{az_{uv}}})`,
  giving the full matrix :math:`J_{\rm native}` that maps that pair's field
  components to the file's native feed voltages; the per-direction rotation
  :math:`R(\psi(s))` carries the celestial :math:`(\hat{\mathbf N},
  \hat{\mathbf E})` pair the coherency is stated in into the beam-frame pair
  (``psi`` is the position angle of the beam frame's own zenith, the
  parallactic angle without a pointing offset), and the runtime composes
  :math:`E = C^\dagger J_{\rm native} R(\psi(s))` so that
  :math:`C\,E = J_{\rm native} R(\psi(s))` holds exactly against the chain's
  own ``C``. That rotation belongs to ``E``: a full-efield antenna must
  resolve to a ``fixed`` or unspecified mount, for which ``P`` is the identity,
  and is rejected on any other mount rather than rotated twice.

An antenna with neither keeps today's byte-identical scalar response.

The high-level API does not accept a caller-supplied Jones chain. A circular
receptor basis is expressed by the receptor terms below rather than by the beam
evaluator, and a full-efield file's own feed pair is required to agree with
every antenna it is assigned to rather than overriding the receptor model.

Polarization conventions
------------------------

Stokes :math:`I` is total intensity, :math:`Q` and :math:`U` are linear
referenced to the celestial frame with position angle measured from North
through East, and :math:`V = \mathrm{RCP} - \mathrm{LCP}` in the IAU sense. In a
canonical sky basis ordered ``(North, East)``, the brightness matrix is

.. math::

   B = \frac{1}{2}
   \begin{bmatrix} I + Q & U + iV \\ U - iV & I - Q \end{bmatrix}.

The one-half factor is RadioSim's half-power convention, so
:math:`\operatorname{Tr}(B)=I` rather than :math:`2I`. In an ideal matched
unit-response system this also gives :math:`V_{xx} + V_{yy} = I` and
:math:`V_{RR} + V_{LL} = I`; heterogeneous or non-unitary Jones chains need not
preserve those sums. The ``U + iV`` placement in the ``[0, 1]`` element is the
literature convention for linear feeds under the IAU definition of :math:`V`;
earlier RadioSim releases carried the mirror-image sign, which is only
observable in the cross hands of a source with non-zero :math:`V`. See
:doc:`../migration_guide`.

Receptor and basis terms
------------------------

The ``receptors`` configuration section (see :doc:`configuration`) resolves once
into an array-wide receptor inventory and exactly one output basis. Two chain
terms carry it.

``C`` (``ReceptorConfigJones``) is what the receptor physically is. For an
antenna with feed rotation :math:`\chi`,

.. math::

   C_p = M(\mathrm{basis}_p)\, R(\chi_p), \qquad
   R(\chi) = \begin{bmatrix} \cos\chi & \sin\chi \\
                            -\sin\chi & \cos\chi \end{bmatrix},

with :math:`M(\mathrm{linear}) = P` and :math:`M(\mathrm{circular}) = S`, where

.. math::

   P = \begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}

maps ``(North, East)`` sky columns to ``(X=east, Y=north)`` receptor rows, and

.. math::

   S = \frac{1}{\sqrt{2}}
   \begin{bmatrix} 1 & i \\ 1 & -i \end{bmatrix}

maps the same sky columns to unitary circular rows ordered :math:`(R, L)`.

``H`` (``BasisTransformJones``) is which basis the result is reported in:
:math:`H=M_\mathrm{output}M_\mathrm{native}^H`.  This gives :math:`I_2` when
native and output bases match, :math:`SP` for linear native into
``circular_rl``, and :math:`PS^H` for circular native into ``linear_xy``. Both
terms are always present, and unitary for an ideal pair. For the default unrotated linear array,
:math:`C=P` and :math:`H=I_2`.

For two antennas sharing one basis with zero rotation, the resulting
correlations are

.. math::

   \begin{aligned}
   V_{xx} &= (I - Q)/2, & V_{xy} &= (U - iV)/2, \\
   V_{yx} &= (U + iV)/2, & V_{yy} &= (I + Q)/2,
   \end{aligned}

in the linear basis and

.. math::

   \begin{aligned}
   V_{RR} &= (I + V)/2, & V_{RL} &= (Q + iU)/2, \\
   V_{LR} &= (Q - iU)/2, & V_{LL} &= (I - V)/2,
   \end{aligned}

in the circular basis. A linear feed rotation by :math:`\chi` rotates
:math:`(Q, U)` by :math:`2\chi` and leaves :math:`I` and :math:`V` unchanged; a
circular rotation leaves :math:`RR` and :math:`LL` unchanged and multiplies
:math:`RL` by :math:`e^{-2i\chi}`. For an unpolarized source with a matched
unitary receptor/reporting transform and common scalar response :math:`c`, the
reported matrix is :math:`c I_2`: its trace is :math:`2c` and the cross hands
vanish in every supported basis. The unit-response case has :math:`c=I/2`.

Cross-basis reporting and interpretation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Converting a circular-native antenna into a linear output basis, or the reverse,
is always an exact unitary coordinate change applied after the antenna's
native-feed effects. What is conditional is a different interpretation: the
reported result is equivalent to a hypothetical antenna whose same component
matrices acted natively in the output basis only when those matrices commute
with ``H``. Reachable non-commuting cases include:

* ``jones.D`` — any non-zero leakage. ``D`` is not diagonal, so it does not
  commute with the basis change ``H``, and the reported correlations carry
  ``H D H^{H}`` rather than ``D``. The difference from the hypothetical
  output-native instrument is first order in :math:`|d|`.
* ``jones.G``, ``jones.B``, ``jones.Kd`` or ``jones.Rc`` configured **per feed**
  — a gain, bandpass, delay or reflection that differs between an antenna's two
  feeds. Each is diagonal, so it commutes with ``H`` only when its two diagonal
  entries agree; a feed-asymmetric one does not, and the error is first order in
  the feed ratio :math:`(g_0 - g_1)/(g_0 + g_1)`. A feed-symmetric value is
  scalar and commutes with ``H``. ``jones.X`` is per construction a *relative*
  phase between the two feeds; whenever its two diagonal entries differ it is
  not feed-symmetric and generally does not commute with ``H``. If a resolved
  ``X`` matrix is exactly :math:`I_2`, it is neutral and commutes trivially.

RadioSim makes no approximation here: the forward model applies each term in
the antenna's own basis at its own place in the chain, and the reported cube is the exact coordinate
transform of that result. The only invalid shortcut is interpreting a
cross-basis result as though the same non-commuting electronics belonged to a
native output-basis antenna. To inspect receptor-frame quantities directly, set
``receptors.output_basis`` to the antennas' own basis, which makes ``H`` the
identity.

General feed pairs
~~~~~~~~~~~~~~~~~~

An antenna with a general pair (``receptors.*.feeds``, see
:ref:`General feed pairs <receptor-feed-pairs>`) has one response row per feed,

.. math::

   r(t, \epsilon) = \cos\epsilon\,(\cos t, \sin t)
   + i s \sin\epsilon\,(-\sin t, \cos t), \qquad
   C_p = \begin{bmatrix} r_1 \\ r_2 \end{bmatrix},

which is not unitary when the feeds are elliptical and not orthogonal, and not
even a scaled unitary when they are not orthogonal. The chain carries it
unchanged: :math:`V_{pq} = \ldots C_p E_p P_p \ldots B \ldots (C_q E_q P_q)^H`.
Three places used to rely on :math:`C^H = C^{-1}`:

* ``H``: :math:`H C = M_\mathrm{out} R(\chi)` needs an ideal native basis. A
  general pair has none, so ``H = I_2`` and the products are reported natively
  under the pair's labels; another output basis is refused.
* The squinted beam: the native feeds see their own displaced beams,
  :math:`C E = D_b C`, so :math:`E = C^{-1} D_b C` -- a change of coordinates,
  which equals :math:`C^H D_b C` only for unitary ``C``. An ideal pair keeps the
  :math:`C^H` form and its bits.
* The full-efield beam: :math:`C E = J_\mathrm{native} R(\psi)` makes ``C``
  cancel, so a feed ellipse would never be read. The file's native-feed efield
  already is the feeds' polarization response; a general pair is refused there.

The ``mmode`` solver (its governed receptor cells rebuild an ideal ``C``) and
the pyuvdata exports (feed metadata records only an ideal feed at an angle)
refuse a general pair too. The noise stage reads each receptor's power from the
run's own auto-correlations, which carry ``C``, so the per-correlation variance
keeps its form; the inter-product covariance it already omits is, for a
non-orthogonal pair, nonzero even for an unpolarized sky.

Feeds tabulated against frequency
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A general pair or a single feed may be tabulated (:ref:`feeds that vary with frequency <receptor-frequency-tables>`);
``C`` is then :math:`C_p(\nu)`, one matrix per antenna and channel. Between
the table frequencies :math:`\nu_i` and :math:`\nu_{i+1}`, with
:math:`w = (\nu - \nu_i)/(\nu_{i+1} - \nu_i)`, a feed's row is

.. math::

   \text{linear\_angles:}\quad & r\bigl(t_i + w\,(t_{i+1} - t_i),\;
   \epsilon_i + w\,(\epsilon_{i+1} - \epsilon_i)\bigr) \\
   \text{linear\_response:}\quad & \frac{r_i + w\,(r_{i+1} - r_i)}
   {\lVert r_i + w\,(r_{i+1} - r_i) \rVert}

Both keep unit-norm rows. What composes with ``C`` follows it channel by
channel:

* ``H`` is :math:`I_2` at every channel: the products keep the declared labels
  across the band, and no conversion into another basis is defined.
* A squinted beam is :math:`E(\nu) = C(\nu)^{-1} D_b(\nu) C(\nu)` for a pair
  and :math:`d(\nu) I_2` for a single feed, so :math:`C E = D_b C` holds at each
  channel. The bound on :math:`|\det C|` is checked at every channel.
* A full-efield beam is refused, as for any general pair: its file already is
  the feeds' response at each frequency, so the table would never be read.

Single feeds
~~~~~~~~~~~~

An antenna with one receptor (``receptors.*.single_feed``, see
:ref:`Single feeds <receptor-single-feeds>`) has the one response row :math:`c = r(t,
\epsilon)` in its label's slot :math:`a` and an exact zero row in the other:
:math:`C_p = [c; 0]` or :math:`[0; c]`. The 2x2 chain runs unchanged; every
product that would read the zero row is absent from the result (flagged, zero
weight, NaN). For a baseline whose antennas carry slots :math:`a` and
:math:`b`,

.. math::

   V_{pq}[a, b] = c_p\,E_p P_p \ldots B \ldots (c_q\,E_q P_q)^H .

With :math:`B = \tfrac12\begin{bmatrix} I+Q & U+iV \\ U-iV & I-Q
\end{bmatrix}` in ``(North, East)``, an ideal ``x`` feed (East) measures
:math:`XX = (I-Q)/2`, an ideal ``y`` feed (North) :math:`YY = (I+Q)/2`, an
``x`` with a ``y`` :math:`XY = (U-iV)/2`, and an IAU ``r`` feed
:math:`RR = (I+V)/2`. ``stokes_i()`` of a result whose baselines lack a
parallel hand is therefore NaN there, not one hand.

What each term does with one feed:

* ``G``, ``B``, ``Rc``, ``Kd`` act on the feed's own diagonal entry; a
  ``per_antenna`` entry naming the absent feed would never be read and is
  refused.
* ``P``, ``T``, ``Z`` and a scalar ``E`` act on the sky side, through ``c``.
* A squinted beam: the feed sees its own displaced beam, :math:`c E = d\,c`,
  so :math:`E = d\,I_2` with :math:`d` the sample of the beam displaced for
  the feed's label (the ``positive_native_feed`` sign rule).
* ``D`` is the leakage between an antenna's two receptors and ``X`` the phase
  of receptor 1 relative to receptor 0; neither exists with one receptor (a
  lone feed's response to the orthogonal polarization is its ellipse, its own
  phase is ``G``'s), so either is refused in a run with a single-feed antenna.
* ``M`` multiplies the products a baseline forms; an entry other than ``1`` on
  a product it does not form is refused. ``Q`` acts.
* A full-efield BeamFITS file: :math:`E = c^\dagger j\,R(\psi)` with :math:`j`
  the file's row for the feed's label, so :math:`c E = j\,R(\psi)` because
  :math:`c c^\dagger = 1`. ``c`` cancels, so the file and the receptor must name
  the same ideal feed at the same angle. The analytic ``short_dipole``, the
  ``mmode`` solver and the UVData, UVFITS and Measurement Set exports refuse a
  single feed. ``H = I_2``: a basis change needs both
  components of the field, so ``output_basis`` must be the label's basis.

Noise is drawn per receptor as for a pair: a formed product ``ab`` has
:math:`E|n|^2 = P_{pa} P_{qb} / (\Delta\nu\,\tau)`, and the counter-based
generator gives each formed product the unit draw a dual array gives it at the
same time, channel, antenna pair and product (only the scale, through
:math:`P`, differs).

Parallactic-angle boundary
~~~~~~~~~~~~~~~~~~~~~~~~~~

``feed_rotation_deg`` is the **static** part of the receptor orientation, in the
topocentric frame, for the whole observation. ``C`` is therefore
time-independent, and the time-dependent part is a separate term: ``P``
(``ParallacticAngleJones``), which is implemented and documented in
:doc:`jones_terms`.

The two compose, and this is the composition the ordering below exists for:

.. math::

   C_p\,P_p = M(\mathrm{basis}_p)R(\chi_p)R(\beta_p)
             = M(\mathrm{basis}_p)R(\chi_p+\beta_p),

with :math:`\beta_p(s,t)` the receptor-frame angle of ``receptors.frame``
(:math:`0` for ``celestial``, the per-direction parallactic angle for
``az_za``, the Ludwig-3 angle about the boresight for ``ludwig3``), so the
static feed rotation and the frame rotation **add**. There is no
double-rotation and no dropped one. The frame has no default; it is required
whenever it can change the result, and it never rotates an ``equatorial``
antenna or a full-efield beam. See :doc:`jones_terms` for the formulas and
messages.

How the m-mode solver reads the same terms
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``execution.simulator: mmode`` (:doc:`../api/algorithms`) is a second complete
forward model, not a second convention. It builds the *same* reference-phase
response the direct RIME builds and then expands it in spherical harmonics, so
the receptor terms above enter it unchanged:

.. math::

   J_{p}(\hat n) = M_p\,E_p(\hat n)\,B_p(\hat n)\,T_p(\hat n)\,Z_p(\hat n),
   \qquad M_p = H_p\,(G B R_c K_d X D)_p\,C_p,

with :math:`M_p` read from the same
:func:`~radiosim.core.jones.receptor.receptor_matrix` and
:func:`~radiosim.core.jones.receptor.basis_transform_matrix` the chain uses (or,
with a term between them, from the chain itself), and :math:`B_p` the map from the
frozen celestial pair into the basis of a receptor fixed to the ground, the
identity for one that follows the sky. Which terms a run may configure is listed
in :ref:`the m-mode scope <mmode-jones-scope>`. The
kernel per Stokes component is
:math:`\bigl[J_p P^X J_q^H\bigr]_c K_{pq} H`, so a receptor permutation, a feed
rotation or a cross-basis output changes an m-mode run exactly as it changes a
direct one. Omitting :math:`M_p` would be invisible in Stokes :math:`I`, because
:math:`M P^I M^H = \tfrac12 M M^H = \tfrac12 I_2` for a unitary receptor, and
wrong in every polarized component -- which is why it is part of the kernel
rather than a relabelling applied to the finished correlations.

Two constraints follow from the harmonic expansion rather than from the chain.

First, the spin expansions are written in the spherical :math:`(\theta,\phi)`
basis, whose :math:`\theta` points *South*, while RadioSim's brightness matrix
is ordered ``(North, East)``. The bridge is one matrix,
:math:`D = \operatorname{diag}(-1, 1)`: the kernel uses :math:`D P^X D` and the
sky uses the matching field relabelling :math:`U_H = -U`. :math:`D` is
**not** the east-X permutation :math:`P` and does not replace it --
:math:`P` is antidiagonal and stays inside :math:`J_{NE}`, :math:`D` is diagonal
and is applied on both sides of the same brightness matrix. No further fitted or
configurable :math:`V` flip exists.

Second, the constant chain terms act in the **celestial** tangent basis of each
direction -- the same basis the spin expansions use -- because that is where the
direct RIME builds its coherency. Constant coefficients on spin-weighted fields
preserve the integrand's spin weight, which is what keeps the
spin-:math:`\pm2` quadrature spectrally exact. A ground-anchored response is
carried into that basis per direction by :math:`B_p`. The Faraday rotation of
``Z`` needs no such map: it rotates the tangent plane, and a rotation of the
plane has the same matrix in every right-handed orthonormal pair.

Chain order
-----------

The canonical factorization, leftmost factor nearest the correlator, is

.. math::

   J_p = H_p\, G_p\, B_p\, Rc_p\, Kd_p\, X_p\, D_p\, C_p\, E_p\, P_p\, T_p\, Z_p,

with the geometric phase K applied separately by the solver. ``H`` is leftmost
because it is a reporting-basis change performed at the correlator, and ``C``
sits between the sky-side direction-dependent terms (``E``, ``P``, ``T``, ``Z``)
and the electronics-side direction-independent terms (``D``, ``X``, ``Kd``,
``Rc``, ``B``, ``G``), because leakage, delays and gains are defined in the
receptor's own basis. ``JonesChain`` composes
``terms[0] @ terms[1] @ ... @ terms[-1]``, so terms are added in that same
left-to-right order and the leftmost factor is applied last.

What in that order is physical, and what is convention
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Physical, and tested.** ``D`` sits correlator-side of ``C``: leakage is a
  property of the receiving hardware and is defined in the receptor's own basis,
  which is why its coefficients are indexed by feed 0/1 rather than by
  ``x``/``y``. The same applies to ``X``, ``Kd``, ``Rc``, ``B`` and ``G``.
* **Convention, because the factors commute.** The relative order of ``G``,
  ``B``, ``Rc``, ``Kd`` and ``X`` among themselves. All five are diagonal 2×2
  matrices in the same basis, and diagonal matrices commute. Their mutual order
  is fixed here so the chain has one shape, one provenance string and one test;
  it is **not** a physical claim. ``D`` is *not* in that set — it is
  off-diagonal, and it does not commute with a feed-asymmetric ``G``, ``B``,
  ``Kd`` or ``Rc``, nor with ``X``.
* **Physical, and tested.** ``P`` sits **sky-side** of ``C`` and ``E``. A field
  rotation acts on the incoming field in the linear topocentric frame, before
  the receptor sees it, so
  :math:`C_p P_p=M(\mathrm{basis})R(\chi_p+\alpha_p)` is a single rotation of
  the receptor pair. Earlier releases placed ``P``
  correlator-side of ``C``; that is wrong for
  a circular receptor, where it would apply a real 2x2 rotation to the
  :math:`(R, L)` pair. Since
  :math:`S R(\alpha_p)=\mathrm{diag}(e^{-i\alpha_p},e^{+i\alpha_p})S`, the
  correct effect on circular polarizations is a pair of opposite phases, which
  multiplies :math:`V_{RL}` by :math:`e^{-2i\alpha_p}` and :math:`V_{LR}` by
  :math:`e^{+2i\alpha_p}`. The retired earlier linear binding
  used :math:`M_{\mathrm{old}}=I_2`; that special case made the two placements
  agree and hid the error while ``P`` did not exist. The current east-X binding
  uses :math:`M(\mathrm{linear})=P`, and
  :math:`P R(\alpha_p) \ne R(\alpha_p)P` for a generic rotation with
  :math:`\sin(\alpha_p) \ne 0`. The executable oracle
  therefore distinguishes the orders for both linear and circular receptors.
  See :doc:`../migration_guide`.
* **Physical, and tested whenever ``E`` is non-scalar.** The relative order of
  ``E`` and ``P``. For a beam declaration that authors neither
  ``beams.squint`` nor ``normalization: uvbeam_peak_common_v1``, ``E``
  is a scalar complex voltage on the diagonal, so it
  commutes with everything and ``C E P`` and ``C P E`` remain numerically
  identical — the order was fixed at ``C E P`` in anticipation of a
  non-scalar ``E``. Both of those declarations are that non-scalar ``E``: the
  chain order does
  not change, but it is no longer a convention with nothing to test. On a
  rotated **linear** receptor, ``C E P`` (physically correct, because a field
  rotation acts on the incoming field before the receptor and the beam see
  it — the same reasoning as the ``P``/``C`` bullet above) and ``C P E``
  differ, and this is an executable order-matters oracle.

  The two cases differ in what a *circular* receptor does to that oracle. For
  squint, on *any* **circular**
  receptor the composed
  :math:`E = C^\dagger \operatorname{diag}(b_0, b_1)\, C` reduces to
  :math:`\frac{b_0+b_1}{2}I_2 - \frac{b_0-b_1}{2}\sigma_y`,
  independent of the feed rotation :math:`\chi`, which commutes exactly with
  every real rotation :math:`R(\theta) = \exp(i\theta\sigma_y)`; a
  circular-receptor order control is therefore identically zero by this exact
  algebraic identity, not because the physical effect is absent — squint still
  leaves :math:`|E_{01}| = |b_0 - b_1|/2 > 0`. See :ref:`stage2-beam-squint`.
  That vanishing followed from :math:`D_b` being diagonal, which a general
  :math:`J_{\rm native}` is not, so the full-efield ``E`` of
  :ref:`stage3-full-efield` makes the order observable on **both** receptor
  bases: writing
  :math:`E = a I_2 + b\sigma_x + c\sigma_y + d\sigma_z`, the exact condition
  for :math:`E` to commute with every real rotation is :math:`b = d = 0`, and
  :math:`E_{00} - E_{11} = 2d` with :math:`E_{01} + E_{10} = 2b` measures it
  directly.

The two terms outside the chain
-------------------------------

``M`` (per-baseline closure error) and ``Q`` (time and bandwidth smearing) are
implemented, and neither is in the chain above. They are baseline-dependent, so
they cannot be written as :math:`J_p C J_q^H` at all, and they apply by
**Hadamard product** — element by element — rather than by matrix
multiplication:

* ``Q`` is a real attenuation per ``(baseline, direction)``, multiplied into the
  visibility sum beside the Gaussian morphology envelope;
* ``M`` is a complex 2×2 per baseline, multiplied into the finished correlation
  matrix.

They descend from ``JonesBaselineTerm`` rather than ``JonesTerm``, and
``JonesChain.add_term`` rejects them by type: a category error that used to
surface as an ``AttributeError`` deep inside evaluation is now a ``TypeError``
at the point of the mistake. See :doc:`jones_terms` for the mathematics of each.

No term is planned any more
---------------------------

Every exported term declares ``term_status: implemented``. Both evaluation
contracts — ``JonesTerm.compute_jones_batch`` and
``JonesBaselineTerm.compute_baseline_factor`` — are ``@abstractmethod``, so a
term that does not implement the contract cannot be constructed at all, and
there is no exported class whose physics is a promise.

Every other Jones class that this package once exported has been removed rather
than kept as a placeholder: turbulent and GPS ionospheres, w-phase and
w-projection, element beams and array factors, fringe fitting, and the leakage,
bandpass, gain and field-rotation variants that were parameterizations of a term
rather than terms of their own -- a per-direction ``P`` subsumes the last of
those exactly. See :doc:`../migration_guide` for the
replacement for each name.

Low-level framework use
-----------------------

The API reference exposes low-level classes for development and inspection.
Read their individual docstrings and tests before use. Beam ownership remains
with the high-level canonical system; numeric analytic primitives do not form
a second configuration or runtime API.
