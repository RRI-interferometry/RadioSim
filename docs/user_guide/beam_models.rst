Beam Models
===========

``beams`` is a strict discriminated union. Each document selects one complete
mode; unknown fields and incomplete mode shapes are rejected.

Illumination is not the receptor
--------------------------------

``beams`` owns aperture **illumination**: how a reflector is fed with power, in
the vocabulary ``illumination``, ``taper``, and edge angle. The receiving
**receptor** — which orthogonal feed pair each antenna has and which
polarization basis results are reported in — is owned by the separate
``receptors`` section documented in :doc:`configuration`. The two vocabularies
are deliberately disjoint, in configuration and in source identifiers, so that
"feed" never means two things at once. Choosing ``circular`` receptors does not
change any beam model, and choosing an illumination model does not change any
correlation label.

Runtime boundary
----------------

The high-level ``Simulator`` activates all four modes below. Source resolution
first creates immutable definitions, instrument resolution supplies canonical
antenna identities, and setup then resolves complete assignments and atomically
loads one canonical per-antenna ``BeamSystem``. Beam assignment, file,
metadata, frequency-domain,
and sampling-characterization failures occur before device, backend, network,
or sky work. There is no analytic fallback for a FITS declaration.

Analytic mode
-------------

The runnable direct-circular form is:

.. code-block:: yaml

   beams:
     mode: analytic
     model:
       kind: circular_aperture
       taper:
         kind: gaussian
         edge_taper_db: 10.0

Direct circular tapers are ``uniform``, ``gaussian``, ``parabolic``,
``parabolic_squared``, and ``cosine``. Gaussian, parabolic, and
parabolic-squared tapers accept a finite nonnegative ``edge_taper_db``.
Antenna diameters come from canonical instrument resolution; there is no beam
diameter field or hidden diameter fallback.

.. _circular-taper-transforms:

Circular taper transforms
^^^^^^^^^^^^^^^^^^^^^^^^^

Each taper is a radial voltage illumination :math:`f(\rho)` of the circular
aperture, :math:`\rho = 2r/D \in [0, 1]`, and the beam is its exact far-field
transform, normalized to one on boresight:

.. math::

   e(u) = \frac{\int_0^1 f(\rho)\,J_0(\pi u \rho)\,\rho\,d\rho}
               {\int_0^1 f(\rho)\,\rho\,d\rho},
   \qquad u = \frac{D \sin\theta}{\lambda}.

``edge_taper_db`` :math:`T` is the *realized* edge illumination of that
profile, :math:`f(1)/f(0) = C = 10^{-T/20}` in voltage:

.. list-table::
   :header-rows: 1

   * - ``kind``
     - Illumination :math:`f(\rho)`
     - HPBW (:math:`\lambda/D`)
   * - ``uniform``
     - :math:`1`
     - 1.029
   * - ``gaussian``
     - :math:`\exp(-\alpha\rho^2)`, :math:`\alpha = T\ln 10/20` (truncated
       Gaussian, no pedestal)
     - 1.149 / 1.297 / 1.464 at 10 / 20 / 30 dB
   * - ``parabolic``
     - :math:`C + (1-C)(1-\rho^2)`
     - 1.137 at 10 dB
   * - ``parabolic_squared``
     - :math:`C + (1-C)(1-\rho^2)^2`
     - 1.166 at 10 dB
   * - ``cosine``
     - :math:`\cos(\pi\rho/2)`; the edge is exactly zero, so the profile is
       fixed and takes no ``edge_taper_db`` (the field is rejected)
     - 1.297

Every transform is evaluated exactly through Sonine's finite integral
:math:`\int_0^1 (1-\rho^2)^k J_0(x\rho)\rho\,d\rho = \Lambda_{k+1}(x)/(2(k+1))`
with the lambda functions :math:`\Lambda_n(x) = n!\,(2/x)^n J_n(x)`: the
pedestal tapers radiate

.. math::

   e(u) = \frac{C\,\Lambda_1(\pi u) + \frac{1-C}{n+1}\Lambda_{n+1}(\pi u)}
               {C + \frac{1-C}{n+1}},

the truncated Gaussian is the positive series
:math:`e(u) = \sum_{j\ge 1} \alpha^j / (j!\,(e^\alpha - 1))\,\Lambda_j(\pi u)`,
and the cosine profile is expanded in powers of :math:`1-\rho^2` with the
positive coefficients :math:`c_k = a^{k+1} j_{k-1}(a)/(2^k k!)`,
:math:`a = \pi/2`. The series are truncated below ``1e-18`` and agree with an
independent quadrature to about ``1e-15`` over the whole visible range of a
dish with :math:`D/\lambda \le 1000`. A Gaussian edge taper above roughly
600 dB needs more lambda orders than the evaluator supports and is rejected
with ``BeamSamplingDerivationError`` when the beam loads. Widths up to
``float64`` are evaluated in binary64 and returned in the requested beam
precision; ``float128`` uses mpmath start values and an extended-precision
recurrence.

Other analytic variants
^^^^^^^^^^^^^^^^^^^^^^^

The other active analytic variants are:

.. code-block:: yaml

   # Rectangular aperture
   beams:
     mode: analytic
     model:
       kind: rectangular_aperture
       north_length_m: 14.0
       east_length_m: 12.0

   # Elliptical aperture
   beams:
     mode: analytic
     model:
       kind: elliptical_aperture
       north_diameter_m: 14.0
       east_diameter_m: 12.0

   # Analytically derived illumination
   beams:
     mode: analytic
     model:
       kind: analytical_illumination
       illumination:
         kind: corrugated_horn
         pattern: feed          # required: feed | aperture
         focal_ratio: 0.4
         q: 1.15
       taper_profile:
         kind: gaussian
       reflector:
         kind: prime_focus

   # Numerically integrated illumination
   beams:
     mode: analytic
     model:
       kind: numerical_illumination
       illumination:
         kind: open_waveguide
         form: te10_ground_plane_bor1_v1   # required
         pattern: feed
         focal_ratio: 0.4
         b_over_lambda: 0.7                # broad wall (H-plane)
         narrow_wall_over_lambda: 0.35     # this form only
       reflector:
         kind: cassegrain
         magnification: 2.0
         secondary_diameter_m: 1.4   # required

Both illumination models accept ``corrugated_horn`` (``focal_ratio``, ``q``),
``open_waveguide`` (``form``, ``focal_ratio``, ``b_over_lambda``, and
``narrow_wall_over_lambda`` under one form), and ``dipole_ground_plane``
(``form``, ``focal_ratio``, ``height_wavelengths``). Each formula
:math:`P(\psi)` is a function of the angle :math:`\psi` from the axis as seen
from the focus, and every one is normalized to its on-axis value,
:math:`P(0) = 1`; the dipole's ground-plane factor
:math:`\sin(2\pi h\cos\psi)/\sin(2\pi h)` is measured against its boresight
value, as WODEN does.

**The waveguide and dipole forms: ``form``.** These two have an E-plane and an
H-plane pattern, and a circular beam needs one circularly symmetric number at
each :math:`\psi`. ``form`` is required, with no default, and enters the
scientific fingerprint:

- ``open_waveguide``, ``form: te10_ground_plane_bor1_v1`` — the TE10 aperture on
  a ground plane (Balanis, *Antenna Theory*, 4th ed., section 12.5.2):
  E-plane :math:`\sin Y / Y`, :math:`Y = \pi (b_n/\lambda)\sin\psi` with
  ``narrow_wall_over_lambda`` :math:`= b_n/\lambda`; H-plane
  :math:`\cos\psi\,\cos X / (1 - (2X/\pi)^2)`, :math:`X = \pi (a/\lambda)\sin\psi`
  with ``b_over_lambda`` :math:`= a/\lambda` (the broad wall). The two planes
  are reduced to the BOR1 co-polar pattern
  :math:`P = (P_E + P_H)/2`, signed: for a radiator with a single azimuthal
  variation the Ludwig-3 co-polar field is
  :math:`G_{co45}(\psi) - G_{xp45}(\psi)\cos 2\phi` with
  :math:`G_{co45} = (G_E + G_H)/2` (P.-S. Kildal and Z. Sipus, IEEE Antennas
  Propag. Mag. 37(6), 114, 1995; Kildal's 2009 IVS tutorial calls these "the
  BOR1 relations"), so :math:`(P_E + P_H)/2` is its azimuthal average, and the
  :math:`\cos 2\phi` part has no circularly symmetric share.
- ``open_waveguide``, ``form: geometric_mean_te10_v1`` — the form RadioSim used
  before: E-plane :math:`\cos\psi`, H-plane
  :math:`\cos X/(1-(2X/\pi)^2)` without the :math:`\cos\psi` factor, combined
  as :math:`\sqrt{|P_E|\,|P_H|}`. It has no published source and the absolute
  values fold negative lobes up; it refuses ``narrow_wall_over_lambda``. At
  :math:`b/\lambda = 0.7`, 1.4 GHz on a 14 m dish, it differed from a 2-D BOR1
  co-polar aperture model by 7.6e-2 in the 2026-11 audit (comparison W2-12).
- ``dipole_ground_plane``, ``form: short_dipole_bor1_v1`` — a short dipole's
  E-plane factor :math:`\cos\psi` and H-plane factor 1 (Balanis, section 4.7,
  horizontal dipole above a ground plane), each times the ground-plane factor,
  reduced to :math:`(P_E + P_H)/2 = \tfrac{1}{2}(1+\cos\psi)\,
  \sin(2\pi h\cos\psi)/\sin(2\pi h)`.
- ``dipole_ground_plane``, ``form: e_plane_element_v1`` — the earlier form,
  :math:`\cos\psi\,\sin(2\pi h\cos\psi)/\sin(2\pi h)`: the E-plane factor
  applied in every plane.

The waveguide H-plane factor has a removable singularity at :math:`X = \pi/2`
(value :math:`\pi/4`); it is evaluated as
:math:`(\pi/2)\,\mathrm{sinc}\bigl((1-2x)/2\bigr)/(1+2x)`, the same function with
no singular point, so it is accurate to a few ulp next to it (the earlier patch
erred by 2.1e-5 relative at :math:`x = 1/2 + 2\times10^{-12}`).

A point at
fractional radius :math:`r` of a dish of effective focal ratio :math:`M f/D`
sees the focus at :math:`\psi = 2\arctan\bigl(r/(4 M f/D)\bigr)`, with
:math:`M = 1` for prime focus.

**Which kind of number you have: ``pattern``.** RadioSim does not decide what
an illumination formula describes; ``illumination.pattern`` is required, with
no default, and it enters the beam's scientific fingerprint.

- ``pattern: feed`` — the formula is the radiation pattern of the feed at the
  focus (the radiating element that lights the dish; it has nothing to do
  with the receptor of ``receptors:``). A ray to the rim travels farther than a ray to the vertex, so the field
  on the dish is :math:`A(\psi) = P(\psi)\,(1+\cos\psi)/2`, the paraboloid
  space attenuation (Balanis, ch. 15; Ulich 1976, which quotes about −2.5 dB
  at :math:`f/D \approx 0.43`; the formula gives −2.53 dB there). For a horn
  with ``q = 1.15`` at ``f/D = 0.4`` the dish edge is 11.11 dB down rather
  than the formula's 8.24 dB.
- ``pattern: aperture`` — the formula already *is* the field on the dish,
  written as a function of :math:`\psi`; nothing is added, so
  :math:`A(\psi) = P(\psi)`.

**Sizes are in wavelengths, so the illumination does not change with
frequency.** ``b_over_lambda``, ``narrow_wall_over_lambda`` and
``height_wavelengths`` are one number per run, applied at every channel. The
horn, waveguide or dipole therefore keeps its electrical size: at 200 MHz it is
physically half as large as at 100 MHz, the dish field :math:`A(\psi)` is the
same at both, and the beam is a function of :math:`D\sin\theta/\lambda` alone
(``q`` and ``focal_ratio`` are dimensionless too). For all three illuminations
under both models, the response at 200 MHz and :math:`\sin\theta/2` equals the
one at 100 MHz and :math:`\sin\theta` to 2e-15 of the peak (400 directions,
prime focus). A real feed has a fixed
size in metres: its pattern narrows and the edge of the dish darkens as the
frequency rises, which these models leave out. Over a narrow band, give the size
at the band centre, :math:`a\nu/c`. Over a wide band, run each sub-band with its
own value, or use a BeamFITS file, which holds every channel's own beam.

**Bounds.** Both models require the rim to lie below 90 degrees from the axis
as seen from the focus, :math:`\psi_e < 90^\circ`, which is the effective focal
ratio :math:`M f/D > 0.25` (a deep Cassegrain primary with a shallow
equivalent paraboloid is accepted). ``height_wavelengths`` must lie in
:math:`(0, 0.5)`: at half a wavelength the dipole has a null on axis.

**Analytical illumination is an approximation.** It takes one number from the
formula, the dish field at the rim, and assumes the chosen standard profile in
between: its derived taper profile is ``gaussian``, ``parabolic``, or
``parabolic_squared``, and :math:`T = -20\log_{10} A(\psi_e)` is then the
*realized* edge of that profile, exactly as an authored ``edge_taper_db`` is
for a direct taper (see the table above). A rim at least as bright as the
centre cannot be represented by those profiles and is rejected with a message
naming ``numerical_illumination``; this happens for a dipole between a quarter
and half a wavelength high when the rim comes out brighter. ``numerical_illumination``
is the model faithful to the formula: it integrates :math:`A(\psi(r))` itself
and accepts any rim brightness. The Hankel transform
:math:`\int A(r) J_0(\pi u r)\, r\,dr`, :math:`u = D\sin\theta/\lambda`, is a
composite 24-node Gauss-Legendre rule: directions are grouped by
:math:`\lceil\log_2 u\rceil`, each group starts with about one panel per unit of
:math:`u` and doubles the panel count until two successive levels agree to
:math:`256\,\epsilon` of the boresight-normalized response (5.7e-14 in double
precision, 3.1e-5 in single), and an unconverged group raises
``BeamSamplingDerivationError``. Against adaptive ``scipy.integrate.quad`` on
144 cases (three formulas, both patterns, prime focus and Cassegrain,
:math:`D/\lambda` 7 to 1000, main lobe to :math:`u = 0.9\,D/\lambda`) the
largest error was 2.2e-16; the fixed 256-point trapezoid it replaced erred by
up to 5.7e-5 and had the wrong sign far out at :math:`D/\lambda \ge 233`. The
cost grows with :math:`u`: inside three half-power widths it is unchanged
(about 2 ms per 1000 directions), and over the whole sky it is about 0.6 s per
1000 directions at :math:`D/\lambda = 1000` against 4 ms before (measured on
this project's M1 Max under heavy load).

**The analytical model reports its gap.** Every ``analytical_illumination``
handler carries an ``illumination_gap`` record (in ``LoadedBeamState``, so in
the run summary's ``beam`` snapshot and in ``scientific_sha256``):

- ``max_dish_field_difference`` — the largest
  :math:`|A(r)/A(0) - f(r)|` between the true dish field and the assumed
  profile over the lit radii, sampled on 4097 radii;
- ``half_power_width_true`` / ``half_power_width_assumed`` — the full width at
  half the boresight power, in units of :math:`\lambda/D` of
  :math:`u = D\sin\theta/\lambda`, of the true dish field's beam
  (256-node Gauss–Legendre transform over the lit ring) and of the assumed
  profile's beam;
- ``half_power_width_relative_difference`` — assumed / true − 1.

For the horn above with ``pattern: feed`` and a Gaussian profile the field
differs by at most 3.4e-3 and the half-power width by +0.094 %; for a dipole
0.45 wavelengths high (``pattern: feed``, ``f/D = 0.4``) the field differs by
0.83 and the width by −2.1 %. The record names its sampling in ``method``;
in three cases measured its widths agree with a 1024-node transform to
3e-15 and its field maximum with a 65537-radius grid to 2.1e-8.

**Cassegrain.** A ``cassegrain`` reflector takes ``magnification`` :math:`M > 1`
and the required ``secondary_diameter_m``. The feed sees the equivalent
paraboloid of focal length :math:`M F` (Hannan 1961), a ray-optics mapping
for a classical on-axis pair. A test traces rays from the second focus
through an explicit hyperboloid onto the primary and, in the three geometries
it measures, finds :math:`\psi = 2\arctan(\rho/(2MF))` to 1e-12 rad with
:math:`M = (e+1)/(e-1)` for hyperboloid eccentricity :math:`e`, and the
ray-tube power balance reproduces :math:`(1+\cos\psi)/2` to 1e-7. The second
mirror's shadow makes the lit primary the ring
:math:`\epsilon = d_s/D \le r \le 1`; both models integrate that ring and
normalize by the **unblocked** aperture integral, as ``aperture_physics``
blockage does, so the boresight response carries the blockage loss (a
uniformly lit ring gives :math:`2[J_1(x) - \epsilon J_1(\epsilon x)]/x` with
boresight :math:`1 - \epsilon^2`). The analytical model's ring is exact: the
profile restricted to the shadowed disk is expanded in the same lambda
functions. A second mirror at least as wide as an antenna is rejected at
beam-assignment resolution with ``InvalidBeamGeometryError``. With
``aperture_physics.blockage`` the two central disks combine by set union (the
larger one is the shadow and the support legs run from its edge). The mode
leaves out diffraction at the second mirror, shaped mirrors, off-axis layouts
and the wave calculation of the pair. Unblocked offset pairs, shaped ones
included, are :ref:`offset-dual-reflector`; for the rest use a BeamFITS file.

The elliptical aperture is a uniformly illuminated elliptical pupil with
diameter :math:`D_N` along North and :math:`D_E` along East. Mapping the pupil
onto the unit disk turns its Fourier transform into the circular Airy pattern
of the projected diameter, with azimuth :math:`\phi` measured North through
East:

.. math::

   D_\mathrm{eff}(\phi) = \sqrt{D_N^{2}\cos^{2}\phi + D_E^{2}\sin^{2}\phi},
   \qquad
   e(\theta, \phi) = \frac{2 J_1(\pi u)}{\pi u},
   \quad u = \frac{D_\mathrm{eff}(\phi)\sin\theta}{\lambda}.

This is not the ellipse's own polar radius
:math:`1/\sqrt{\cos^{2}\phi/D_N^{2} + \sin^{2}\phi/D_E^{2}}`; the two agree
only on the principal axes.

.. _short-dipole-beam:

Analytic short dipole (full-efield)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: yaml

   beams:
     mode: analytic
     model:
       kind: short_dipole

Every other analytic model is a scalar beam :math:`E = e\,I_2`, whose receptor
orientation comes from ``receptors.frame``. ``short_dipole`` is instead a
**full-efield** beam: two ideal short (Hertzian) dipoles fixed to the ground
along each antenna's receptor ``X`` and ``Y`` directions (``X`` at
``90 + feed_rotation_deg`` and ``Y`` at ``feed_rotation_deg`` degrees, North
through East). Each dipole answers the projection of its axis onto the tangent
plane of the incoming direction, so at a direction :math:`s` with celestial
unit tangents :math:`(\hat N, \hat E)` the receptor-side response is

.. math::

   C\,E(s) = \begin{bmatrix}
       \hat x\cdot\hat N & \hat x\cdot\hat E \\
       \hat y\cdot\hat N & \hat y\cdot\hat E
   \end{bmatrix},

unit at the zenith for both feeds and exactly zero below the horizon. Off the
principal planes the two feeds are unequal and not orthogonal (at zenith angle
45 deg and azimuth 45 deg their responses overlap by 0.25), which no scalar beam
and no receptor frame can express. The pattern is achromatic and does not
depend on the antenna diameter. The field components are those of
``pyuvdata.analytic_beam.ShortDipoleBeam``; RadioSim publishes them through the
same chain-tangent conversion and ``E = C^\dagger J_{\rm native} R(\psi(s))``
composition as a full-efield BeamFITS file (:ref:`stage3-full-efield`), with the
dipole pair turned to the receptor's ``feed_rotation_deg``. A pointing offset
tilts the pair with the beam frame.

Rules: linear receptors only; a ``fixed`` or unspecified mount only
(``FullEfieldMountError`` otherwise); ``receptors.frame`` does not rotate it,
so a polarized sky needs no frame for it; ``squint``, ``surface_error`` and
``aperture_physics`` are refused (a bare dipole has no reflector); both
solvers run it. The name was used before
by a removed *scalar* beam type; see :doc:`../migration_guide`.

Verification: the native field equals pyuvdata's ``ShortDipoleBeam`` to
:math:`7.5\times10^{-16}` (500 random directions; pyuvdata rounds
:math:`\sin(\pi/2 - az)` where RadioSim takes :math:`\cos az`) and :math:`C E`
equals the vector dot products above to :math:`3.7\times10^{-15}` over 400
random directions, three feed rotations and three pointing offsets (``tests/unit/test_core/test_short_dipole_beam.py``).
Against pyuvsim 1.4.0 running ``ShortDipoleBeam``, a Stokes I and V sky agrees
to :math:`2.9\times10^{-14}` relative (3 sources, 3 times, 3 channels,
3 baselines). pyuvsim 1.4.0 with pyradiosky 1.1.0 mirrors the polarization
angle of a polarized full-efield sky, so its Q and U are not a reference;
RadioSim's Q and U responses reproduce pyuvsim's for a reflected input of the
same :math:`|Q + iU|` to :math:`8\times10^{-13}` relative
(``tests/crossvalidation``).

FITS and assignment modes
-------------------------

A FITS source has ``kind: fits``, ``path``, ``normalization: peak`` or
``normalization: uvbeam_peak_common_v1``,
``angular_interpolation: bilinear`` or ``bicubic``, and
``frequency_interpolation: cubic`` or ``linear``. ``peak`` and ``cubic`` are
the defaults; ``angular_interpolation`` has none and must be stated
(:ref:`beamfits-angular-interpolation`).
That one ``normalization`` field selects which of **two** accepted subsets of
the same file RadioSim reads, and nothing else in the document does. A file with
complex samples also needs ``time_convention``, under either subset
(:ref:`beamfits-time-convention`).

The default ``peak`` subset is deliberately scalar. RadioSim accepts finite
``efield`` or ``simple`` data on a regular full-visible-hemisphere ``az_za``
grid, a fixed antenna mount, east-oriented linear X/Y feeds, a finite identity
basis transform, unit bandpass, peak normalization, and a strictly increasing
frequency axis. The evaluated voltage is the scalar complex response on the
diagonal of a 2x2 E-Jones matrix. Power beams, circular feeds in the *file*,
non-identity bases, other coordinate systems or mounts, and arbitrary
cross-polarization are rejected. Angular interpolation is bilinear or bicubic
(:ref:`beamfits-angular-interpolation`); frequency interpolation is exactly
linear or cubic. Neither extrapolates or falls back to another method.

Rejecting circular feeds in a ``peak`` BeamFITS file does not restrict the
receptor model. ``receptors`` supplies the receptor basis and any static feed
rotation independently of the beam, and the scalar E-Jones response multiplies
both bases identically. Polarization leakage is the ``D`` term, configured
under ``jones`` and documented in :doc:`jones_terms`; a beam that genuinely
differs between the two feeds is a *non-scalar* E-Jones, which is the second
accepted subset below (:ref:`stage3-full-efield`).

.. code-block:: yaml

   # One shared source
   beams:
     mode: shared_fits
     beam:
       kind: fits
       path: beams/shared.beamfits
       normalization: peak
       angular_interpolation: bilinear
       frequency_interpolation: cubic
       # time_convention: required here if the file has complex samples

   # Ordered per-antenna FITS assignments
   beams:
     mode: per_antenna_fits
     assignments:
       - antenna: {kind: number, number: 0}
         beam: {kind: fits, path: beams/antenna-0.beamfits, angular_interpolation: bilinear}

   # Ordered analytic/FITS choices with one shared analytic definition
   beams:
     mode: mixed
     analytic_model:
       kind: circular_aperture
       taper: {kind: uniform}
     assignments:
       - antenna: {kind: name, name: ANT0}
         beam: {kind: analytic}
       - antenna: {kind: number, number: 1}
         beam: {kind: fits, path: beams/antenna-1.beamfits, angular_interpolation: bilinear}

Assignments are ordered and nonempty. Antenna references are tagged by
``kind: number`` or ``kind: name``. Configuration resolution preserves those
references without reading FITS content. ``Simulator.setup`` resolves every
reference against the canonical instrument, requires complete coverage, and
loads the resulting handlers atomically.

.. _beamfits-angular-interpolation:

Interpolation between the samples of a BeamFITS file
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``angular_interpolation`` is the spline through the stored azimuth and
zenith-angle samples, for both ``normalization`` values. It is required: the two
splines pass through every sample and differ between them, so a block without it
is refused with a message naming both. A document written before the field was
required behaves as ``bilinear`` did, to the bit: stating it leaves
``scientific_sha256`` and ``provenance_sha256`` unchanged.

``bilinear``
   Error second order in the grid step, at most :math:`h^2|f''|/8` along each
   axis. It never exceeds its neighbouring samples.
``bicubic``
   Error fourth order for a smooth beam: pyuvdata's ``az_za_simple`` with its
   default cubic degrees. It needs at least four zenith-angle rows. It can
   overshoot between samples, and it spreads a jump or noise in the samples over
   the cells around it, so it is the better choice only for a beam that is
   smooth on its grid. The choice is recorded in the beam definition and changes
   ``scientific_sha256``.

Largest error of the response over 60 000 random directions, against closed
forms, for full-efield files of two crossed dipoles, alone and times a Gaussian
power beam of that full width (grid steps are azimuth by zenith angle, peak
response 1):

.. list-table::
   :header-rows: 1

   * - Beam
     - Grid (deg)
     - ``bilinear``
     - ``bicubic``
   * - dipoles
     - 1 x 1
     - 7.6e-5
     - 2.6e-9
   * - dipoles, 30 deg
     - 1 x 1
     - 4.2e-4
     - 9.6e-7
   * - dipoles, 10 deg
     - 1 x 1
     - 3.5e-3
     - 6.2e-5
   * - dipoles, 10 deg
     - 5 x 5
     - 6.5e-2
     - 9.3e-3

On a 1 degree grid one call with 100 000 directions took 341 ms bilinear and
367 ms bicubic for a scalar file, and 276 ms and 388 ms for a full-efield one
(medians of 5, M1 Max).

The m-mode solver's frame certificate integrates each sample over time by
Gauss-Legendre quadrature and refuses a run whose integral still changes when the
rule is refined. The slope of a bilinear beam jumps at every node, which slows
that convergence. One smooth scalar file
(:math:`\cos^2` of the zenith angle, 1 by 5 degree grid, one channel, three
antennas) was refused by ``execution.simulator: mmode`` under ``bilinear``
(``MModeFrameCertificateFailed``) and ran to the end under ``bicubic``.

A full-efield file is not interpolated in its stored components. The azimuth and
zenith-angle directions turn once per turn of azimuth, so next to the zenith even
a uniform field varies as :math:`\cos` and :math:`\sin` of the azimuth, and
interpolating it linearly errs by :math:`\Delta az^2/8` of the field itself.
RadioSim interpolates :math:`K = J_{\rm native} R(az_{uv})^{\mathsf T}`, which is
single valued at the zenith, and turns the result back by :math:`R(az_{uv})`. A
field uniform in that basis has no interpolation error. For the dipoles on a
2 by 1 degree grid the bilinear error within 5 degrees of the zenith is 3.8e-5,
where the stored components give 1.9e-4. The gain is near the zenith, where a
dish beam has its peak. Toward the horizon a bare dipole varies *twice* per turn
in the new basis, and there bilinear is up to twice as far off as it was (3.0e-4
against 1.5e-4 on that grid); use ``bicubic`` or a finer grid if that matters.

What is interpolated, and where
"""""""""""""""""""""""""""""""

Both readings call pyuvdata's ``UVBeam.interp`` with ``az_za_simple``, a
``scipy.interpolate.RectBivariateSpline`` of degree 1 or 3 along both axes with
``s = 0``, in the file's own coordinates: the UVBeam azimuth (East through
North) and the zenith angle. Complex samples are interpolated as their real and
imaginary parts, each by the same spline, never as amplitude and phase. A scalar
(``peak``) file is interpolated in its stored samples; a full-efield file in the
turned-back components described above.

Between frequency samples pyuvdata first interpolates the whole grid along
frequency with ``scipy.interpolate.interp1d`` of the stated
``frequency_interpolation`` (again real and imaginary parts apart), then
interpolates that grid in angle. A channel on a stored frequency is used as
stored. ``cubic`` needs four stored channels and ``linear`` two, and a channel
outside the stored range is refused.

**The azimuth wrap.** pyuvdata continues the azimuth axis by three samples on
each side, copied from the other end. Both readings therefore take the same
value from either side of the wrap: the stored column and its copy one turn on
are both nodes. ``bilinear`` has a slope kink at every node, and the wrap is one
more. ``bicubic`` is twice differentiable in azimuth and zenith angle except at
the wrap, where the three-sample continuation leaves a slope kink of 1.8e-5 of
the slope on a 6 degree grid (below 1e-6 on a 3 degree one), and its error
beside the wrap is the interior error.

**The zenith.** The zenith-angle axis starts at the zenith and the spline uses
it one-sidedly; nothing joins the row at azimuth :math:`\phi` to the row at
:math:`\phi + \pi`. The response at the zenith is single-valued when the stored
zenith row is. A full-efield file must have that row single-valued in its
turned-back form (or have it replaced, ``zenith_row_tolerance``), and its zenith
is read from the stored node at azimuth 0. A scalar file's zenith row is not
checked, so a row that varies with azimuth gives a zenith response that depends
on the azimuth asked for. The slope along a great circle through the zenith has
a kink: of order the grid step under ``bilinear`` and its cube under
``bicubic``. The error keeps the spline's order there. For a pattern centred 3
degrees off the zenith, within 6 degrees of it, ``bilinear`` gave 7.2e-3 and
1.8e-3 at 6 and 3 degree steps and ``bicubic`` 2.9e-4 and 1.9e-5: second and
fourth order, with a larger constant than in the interior
(``tests/unit/test_core/test_beam_angular_interpolation.py``).

**The grid edge and below the horizon.** The zenith-angle axis must reach the
horizon. A direction below the horizon gets a zero response under either
reading, so a beam that is not zero at the horizon steps there. Rows the file
stores below the horizon are never evaluated, but they are data of the spline:
``bilinear`` reads only the two rows around a direction, so they enter only
between the last row above the horizon and the first below it, while
``bicubic`` is a global spline whose value at every direction depends on every
row, with weights falling about fourfold per row away.

Against pyuvsim
"""""""""""""""

pyuvsim interpolates with the same pyuvdata function, bicubic unless its
``BeamList`` is given ``spline_interp_opts``. With the same degrees on both
sides (``{"kx": 1, "ky": 1}`` for ``bilinear``, ``{"kx": 3, "ky": 3}`` for
``bicubic``), measured as a fraction of the largest visibility over 10 point
sources from 0.8 to 86 degrees from the zenith (``tests/crossvalidation``,
pyuvsim 1.4.0, macOS arm64):

.. list-table::
   :header-rows: 1

   * - Beam file
     - ``bilinear``
     - ``bicubic``
   * - scalar Airy pattern of a 10 m dish, 2 degree grid
     - 1.0e-14
     - 1.0e-14
   * - crossed dipoles, full-efield, 5 degree grid
     - 1.5e-3
     - 8.3e-7
   * - ``HERA_NicCST.beamfits``, full-efield, 1 degree grid, pyuvsim's copy given
       RadioSim's zenith row
     - 5.5e-5
     - 8.0e-7
   * - the same, pyuvsim reading the stock file
     - 1.7e-4
     - 1.05e-4

A scalar file is pyuvdata's own under either reading. A full-efield response
differs between the samples by the two codes' interpolation errors, because
pyuvsim interpolates the stored components: against pyuvsim's analytic
``ShortDipoleBeam`` the dipole file errs by 2.0e-3 (RadioSim) and 1.8e-3
(pyuvsim) under ``bilinear``, and 1.1e-6 and 6.5e-7 under ``bicubic``; on a 2.5
degree grid by 3.7e-4 and 4.5e-4, and 5.9e-8 and 3.8e-8. Reading a file with the
other spline than pyuvsim's changes the visibilities by 1.3e-2 (the Airy file)
and 5.6e-3 (the HERA file). On the HERA file what is left under ``bicubic`` is
the zenith row that ``zenith_row_tolerance`` replaces; under ``bilinear`` the
zenith row and the interpolation basis both contribute.

Path and provenance rules
-------------------------

YAML-relative FITS paths use the YAML file's parent. Mapping, typed-model, and
parameter construction require ``base_dir`` for relative FITS paths. ``~`` is
expanded, environment-variable syntax is rejected, and every checked FITS path
must exist, be a readable regular file, and is normalized through symlinks.
``check_input_paths=False`` skips existence/type/readability checks but still
normalizes the path. Each source records its indexed logical path, such as
``beams.assignments[2].beam.path``, in configuration provenance.

Source resolution constructs immutable definitions with deterministic
fingerprints from the complete normalized analytic model or FITS source
options. Path validation does not read FITS content. During setup, canonical
assignment and loading validate the complete scientific subset and publish the
immutable loaded state only after every handler succeeds. Point visibility,
HEALPix visibility, sampling advice, observability, and result provenance all
consume this same ``BeamSystem`` and its detached state.

Pointing offsets and surface errors
-----------------------------------

Two optional ``beams`` blocks describe the mount and the dish rather than the
beam model, so both are accepted in all four modes and both are per-antenna.
Their absence adds no optional pointing or surface-error effect or snapshot, so
otherwise equivalent current runs have the same cube, beam fingerprints, and
``scientific_sha256``.

``beams.pointing`` is a **deterministic mount mispointing**, written in one
named ``form``:

``azimuth_tilt`` (every mount)
   ``azimuth_offset_deg`` turns the dish about the local vertical (North through
   East), then ``elevation_offset_deg`` tilts the boresight that far away from
   the zenith. Because RadioSim's boresight *is* the zenith, the mispointed
   boresight lands at topocentric azimuth ``azimuth_offset_deg`` and zenith
   angle ``elevation_offset_deg``. On an equatorial mount that boresight is
   converted to hour angle and declination and the dish is turned by its own
   axes (see `Body frames`_ below). An offset that lands an equatorial dish's
   boresight on the celestial pole (``cos dec`` at most ``64 eps``) is refused
   (``BeamAngularDomainError``): there the hour angle, and so the dish's turn
   about its boresight, would be set by rounding; write such an offset in the
   ``hour_angle_declination`` form.
``hour_angle_declination`` (``equatorial`` mounts only)
   ``hour_angle_offset_deg`` turns the dish about its polar axis (west
   positive), ``declination_offset_deg`` tilts it about its declination axis
   (toward the celestial pole positive), so the boresight lands at hour angle
   ``hour_angle_offset_deg`` and declination
   ``latitude + declination_offset_deg``. On any other mount it is rejected
   (``PointingFormMountError``); a declination outside ``[-90, 90]`` deg or a
   boresight below the horizon is rejected at beam-system load
   (``BeamAngularDomainError``).

The form is required, and a field of the other form is rejected. The beam is
evaluated at each direction expressed in the antenna's body frame.

For the ``azimuth_tilt`` construction two consequences are exact rather than
small-angle:

- the beam's peak moves by a great-circle angle of exactly
  ``elevation_offset_deg``;
- a pure azimuth offset rotates the pattern about the boresight without moving
  it. That is the alt-az keyhole degeneracy, and it is real physics at a
  zenith-pointed mount, not an approximation: a pure azimuth offset is
  therefore inert for a circular aperture and is *not* inert for the
  rectangular and elliptical ones.

The horizon gate is unchanged and stays on the true topocentric altitude — a
rotation of the beam frame does not move the ground.

``beams.surface_error`` is the **Ruze random-surface RMS**, in metres. Ruze
(1966) gives the reflector's *power* efficiency,

.. math::

   \eta_s(\lambda) = \exp\!\left[-\left(\frac{4 \pi \sigma}{\lambda}\right)^{2}\right],

and RadioSim's ``E`` is a voltage beam, so the factor applied to the beam is
:math:`\sqrt{\eta_s}`. The visibility amplitude on a baseline of two antennas
sharing the same :math:`\sigma` is then scaled by exactly :math:`\eta_s`, which
is what the published equation states. Both closed forms are public as
``radiosim.core.beam.runtime.ruze_power_efficiency`` and ``ruze_voltage_factor``.

Neither effect changes beam loading or deduplication: two mispointed antennas of
the same diameter and model still share one loaded handler, because both effects
are applied around the evaluator rather than inside it. They do enter the
per-antenna ``assignment_fingerprint`` and therefore the beam state fingerprint
and ``scientific_sha256``.

Beam squint is modeled (see `Beam squint`_ below), as is the
cross-polarization of an offset paraboloid (see
`Offset-reflector cross-polarization`_ below) and full
cross-polarization for the full-efield BeamFITS subset (see
`Full-efield BeamFITS`_ below); the deterministic Ruze error-beam
decomposition remains unmodeled.

Body frames
^^^^^^^^^^^

Each antenna's **body frame** is the frame bolted to its dish: body Up is the
boresight and body North and East span the aperture. RadioSim parks every
dish, so the frame is fixed for the run, set by the mount and the pointing
offset. It is defined once per mount type in
``radiosim.core.beam.body_frame`` and used by the beam pattern, the pointing
offset, squint, the ``ludwig3`` receptor frame and the full-efield tangent
rotation, so they cannot disagree.

With no offset every mount is in the same home orientation: the boresight is
the zenith and body East, North, Up are the topocentric ones. Away from home:

``azimuth_tilt`` (``alt-az``, both Nasmyth variants, ``fixed``)
   turn by the azimuth about Up, then tilt toward it. Body North points away
   from the zenith along the boresight's vertical circle.
``polar_axis`` (``equatorial``)
   tilt by ``dec - lat`` about the home declination axis (East), then turn by
   the hour angle about the polar axis ``(0, cos lat, sin lat)``. Body North
   at the boresight is celestial North there, which is why the receptor frame
   never rotates an equatorial antenna.

Two dishes of the two kinds aimed at one point therefore differ by a turn
about the boresight of exactly ``psi + pi``, with ``psi`` the parallactic angle
there (the ``pi`` because alt-az body North points away from the zenith). In
600 random pointings at random latitudes the measured turn differed from
``psi + pi`` by at most 1.8e-15 rad (``tests/unit/test_core/test_body_frame.py``
computes ``psi`` from vectors, not from the module).

.. _stage1-aperture-physics:

Aperture blockage and deterministic surface error
-------------------------------------------------

``beams.aperture_physics`` is the optional array-wide block that turns the
scalar analytic beam from a closed-form far field into **one normalized
aperture transform**. For unmodified pupil :math:`\mathcal P_0`, radial
illumination :math:`A(\mathbf u)`, obstruction mask :math:`M(\mathbf u)` and
deterministic surface height :math:`h(\mathbf u)`, the voltage response is

.. math::

   e(\mathbf q,\lambda)=\frac{1}{N_0}
   \int_{\mathcal P_0} A(\mathbf u)\,M(\mathbf u)\,
   \exp\!\left[-i\frac{4\pi}{\lambda}h(\mathbf u)\right]
   \exp(-i\mathbf q\cdot\mathbf u)\,d^{2}u,
   \qquad
   N_0=\int_{\mathcal P_0} A(\mathbf u)\,d^{2}u,

with the aperture wavevector

.. math::

   \mathbf q=-\frac{2\pi}{\lambda}\cos(\mathrm{alt})\,
   (\cos\mathrm{az},\ \sin\mathrm{az})=-k\,\mathbf s_\perp

in the beam-frame (North, East) axes, so each aperture patch at
:math:`\mathbf u` contributes :math:`\exp(+ik\,\mathbf s_\perp\cdot\mathbf u)`.

**Sign, steering direction and viewing frame.** RadioSim writes a time delay
:math:`\tau` as :math:`\exp(-i\omega\tau)` (the :math:`\exp(+i\omega t)`
phasor convention). The geometric phase
:math:`K=\exp[-2\pi i(\mathbf x_q-\mathbf x_p)\cdot\mathbf s/\lambda]`, with
:math:`V_{pq}` linear in antenna :math:`p` and conjugate-linear in :math:`q`,
factors as :math:`g(\mathbf x_p)\,g(\mathbf x_q)^{*}` with
:math:`g(\mathbf x)=\exp(+ik\,\mathbf s\cdot\mathbf x)`: an element displaced
toward the source receives the wavefront early. A dish is that phased array
summed over its aperture, so the patch at :math:`\mathbf u` carries
:math:`\exp(+ik\,\mathbf s_\perp\cdot\mathbf u)`, while the surface excess path
:math:`2h` is a delay :math:`2h/c` and carries
:math:`\exp(-i\,4\pi h/\lambda)`. The two cancel where
:math:`k\,\mathbf s_\perp\cdot\mathbf u = 4\pi h/\lambda`: an excess path that
grows toward North, :math:`2h=\alpha u_N`, steers the beam peak to
:math:`s_N=+\alpha`, **toward North**, and likewise for East. The aperture axes
are the ground-projected North and East of the beam frame, viewed from the sky
looking down onto the dish; the aperture azimuth :math:`\varphi` of a surface
map is measured North through East in that view. The sign is fixed, not a
setting. The convention record names it ``aperture_axes:
north_east_azimuth_north_through_east_v2`` (``v1`` was the mirrored sign), and
that record enters the fingerprint of every ``aperture_physics`` beam, so a
result made with the old sign does not share a beam fingerprint with one made
now. Reversing it would mirror the beam through the boresight, which
leaves a beam unchanged only when the whole aperture function
:math:`A M \exp(-i4\pi h/\lambda)` is centrally symmetric
(:math:`\mathbf u\to-\mathbf u`): even-:math:`m` surface modes and a
centrally symmetric mask. An odd-:math:`m` mode, a single leg, a tripod or an
opposed leg pair of unequal widths is not. It is checked against a phased array built from ``K``, against the
closed-form steered disk pattern of a pure tilt, and against an OSKAR station
beam of the same phase screen (``tests/fixtures/oskar_coma_station_answers.py``;
OSKAR has no reflector integral, so it confirms the pairing of the geometric
phase with a delay, not the height-to-path mapping).

Three properties of that single integral matter in practice:

- :math:`N_0` is **always** the unmodified ideal-aperture integral. It is not
  recomputed after masking and the modified beam is never re-peak-normalized,
  so blockage and aberration loss appear exactly once in ``E`` — the boresight
  response of a blocked uniform aperture really is :math:`1-\epsilon^{2}`, not
  one.
- the mask and the phase are applied *inside* the integral. Two separately
  evaluated far-field patterns must never be multiplied together, because the
  Fourier transform does not distribute over aperture multiplication.
- the aperture axes are ``(north, east)`` and aperture azimuth
  :math:`\varphi = 0` points north and increases through east, matching
  RadioSim's topocentric azimuth.

.. code-block:: yaml

   beams:
     mode: analytic
     model:
       kind: circular_aperture
       taper: {kind: uniform}
     aperture_physics:
       normalization: unmodified_ideal_aperture_v1
       blockage:
         central_diameter_ratio: 0.15     # 0 < epsilon < 1
         support_legs:
           - {position_angle_deg: 0.0, width_m: 0.3}
           - {position_angle_deg: 180.0, width_m: 0.3}
       zernike_surface:
         convention: radiosim.real_unit_rms_disk_surface_height.v1
         modes:
           - {n: 2, m: 0, surface_height_coefficient_m: 0.0005}

**Supported pupils.** The transform needs one exact compact aperture-plane
profile, which only ``circular_aperture`` with a ``uniform``, ``parabolic`` or
``parabolic_squared`` taper, and ``analytical_illumination`` with a
``parabolic`` or ``parabolic_squared`` taper profile, provide. The pupil is
the realized-edge pedestal :math:`C + (1-C)(1-\rho^2)^n` of
:ref:`circular-taper-transforms`, normalized to unit mean (convention
``radiosim.circular_stage1_pupil_profiles.v2``), so the unmasked, unaberrated
transform is exactly the scalar beam. The Gaussian and cosine profiles are not
members of this frozen profile set, and the numerical illumination response is
a converged numerical Hankel transform of the illumination formula, not a
retained pupil profile. Those, along with the rectangular and elliptical families and
every BeamFITS source, are rejected with a typed ``UnsupportedConfigError``. A
FITS file already contains its own aperture physics; applying this block on top
would double count it.

**Blockage geometry.** A support leg is the closed radial strip of physical
width ``width_m``, running from the edge of the central shadow to the ideal
pupil edge and centred on ``position_angle_deg`` measured North through East.
It is one *outward half-strip*, so a structure crossing the whole dish is
authored as two records 180 degrees apart. Masks combine by set union, so an
overlap is removed once rather than twice. For uniform illumination, no legs,
and :math:`x = \pi D \sin\theta / \lambda`, the response reduces to the
published blocked-aperture form

.. math::

   e_\epsilon(x)=\frac{2\left[J_1(x)-\epsilon J_1(\epsilon x)\right]}{x},
   \qquad e_\epsilon(0)=1-\epsilon^{2},
   \qquad \eta_b=(1-\epsilon^{2})^{2},

(`NASA TM X-63186 <https://ntrs.nasa.gov/citations/19680013447>`_;
`ITU-R SA.2401-0 <https://www.itu.int/pub/R-REP-SA.2401-2017>`_). For a tapered
illumination the boresight loss is illumination-weighted and is **not**
:math:`1-\epsilon^{2}`. A leg wider than an antenna's resolved aperture
diameter is rejected at beam-assignment resolution with
``InvalidBeamGeometryError``, because per-antenna diameters exist only after
the instrument resolves.

**Surface height.** ``zernike_surface`` takes exactly ``convention`` and a
non-empty ``modes`` sequence, and every mode has exactly the three keys ``n``,
``m`` and ``surface_height_coefficient_m``. The basis is R. J. Noll's real
unit-RMS *disk* basis (`JOSA 66, 207 (1976)
<https://opg.optica.org/josa/abstract.cfm?uri=josa-66-3-207>`_,
DOI 10.1364/JOSA.66.000207), normalized so that
:math:`(1/\pi)\int Z_n^m Z_{n'}^{m'}\rho\,d\rho\,d\varphi = \delta`. Validation
requires :math:`0 \le n \le 32`, :math:`|m| \le n` and :math:`n-|m|` even;
duplicate ``(n, m)`` pairs are rejected, and piston ``(0, 0)`` and tip/tilt
``(1, \pm 1)`` are rejected because instrumental delay and deterministic
pointing already own those effects. No Noll or OSA single index is accepted.

Each coefficient is signed **aperture-equivalent** reflector surface-height
error in metres, that is one half of the reflected optical-path difference. A
physical normal displacement :math:`\delta_n` at incidence angle :math:`i` maps
to :math:`h = \delta_n\cos i`; RadioSim never invents :math:`i` from the beam
model, so :math:`h=\delta_n` only at normal incidence. Because the signed
excess path is exactly :math:`2h`, the positive-delay convention gives the
phase factor :math:`\exp(-i\,4\pi h/\lambda)`.

After a blockage mask is applied these ordinary disk functions are no longer
orthogonal over the transmitting annulus, so the quadrature sum of coefficients
is *not* the RMS over that annulus — the annular basis is a different one
(V. N. Mahajan, `JOSA 71, 75 (1981) <https://doi.org/10.1364/JOSA.71.000075>`_).

**Numerics.** The integral is evaluated by a boundary-fitted polar
Gauss-Legendre rule whose radial panels split at the central-shadow radius,
every leg saturation radius, every support-topology radius and every periodic
cut, and whose per-panel orders are seeded from both the far-field bandwidth
and the surface-phase bandwidth. Every tolerance, order and resource cap is
fixed by the design and cannot be authored in YAML. Directions are solved in
internal batches of at most 256, and the orders and the convergence test are
set per batch, so a value depends on its batch within the convergence
tolerance. The fixed phase-evaluation cap bounds one solve: a batch over it is
solved as its two halves, each exactly as a call with that half alone would
solve it, and only a single direction over the cap is refused. Extended-precision beams
keep their width: nodes, weights and accumulation never pass through float64
when the resolved dtype is wider.

Ruze scattered-power diagnostic
-------------------------------

``beams.surface_error`` keeps its accepted coherent-voltage meaning exactly.
On top of it, one antenna may declare an optional *ensemble-power* diagnostic:

.. code-block:: yaml

     surface_error:
       default:
         rms_surface_error_m: 0.001
         error_beam_diagnostic:
           kind: gaussian_covariance_power
           correlation_length_m: 0.25

The literal ``gaussian_covariance_power`` names a complete field law, not just a
radial function: a real, zero-mean, jointly Gaussian, second-order stationary
aperture-equivalent surface-error field with
:math:`\rho_h(\Delta)=\exp[-(|\Delta|/L)^{2}]`. It is that law's
*characteristic function*, not its covariance alone, that licenses the
mutual-coherence kernel :math:`\exp\{-s^{2}[1-\rho_h]\}`; a
covariance-matched non-Gaussian field gives a different kernel.
``rms_surface_error_m`` is the pointwise standard deviation of the random
residual left *after* the configured deterministic Zernike map, never a value
inferred from those coefficients.

Read the record with
:meth:`~radiosim.core.beam.runtime.BeamSystem.evaluate_ruze_power_diagnostic`.
It reports coherent-main power, total ensemble power, and their non-negative
scattered difference at every requested direction, together with a convergence
record whose Poisson tail, separation-truncation bound, separation residuals,
paired-pupil residuals and imaginary residual are all retained separately.

Three properties are worth stating plainly:

- it is **not a Jones voltage**. ``sqrt(B_main + B_error)`` would invent a phase
  and perfectly correlated structure, so no complex field is derived from it, it
  never enters a cross-correlation Jones matrix, and requesting it neither calls
  nor changes ``evaluate_jones``. Configuring it *does* change the scientific
  fingerprint; evaluating it repeatedly changes nothing;
- the whole algorithm is host-side, so the method takes no backend argument; and
- version 1 requires an **unobstructed** pupil. With a blockage authored, the
  paired region is the intersection of two shifted copies of the support mask,
  which needs a second boundary and topology-root family this version does not
  freeze, so the diagnostic is refused for that antenna with issue code
  ``beam.ruze_power_diagnostic.unsupported_obstruction``.

The evaluation works in the *separation* variable. Writing
:math:`f = A M e^{-i\phi_{\rm det}}` and
:math:`C(\boldsymbol\Delta)=\int f(\mathbf r) f^{*}(\mathbf r-\boldsymbol\Delta)\,d^{2}r`,
each Poisson mixture term is

.. math::

   P_m(\mathbf q)=\frac{1}{|N_0|^{2}}\int_{\mathbb R^{2}}
   C(\boldsymbol\Delta)\,e^{-i\mathbf q\cdot\boldsymbol\Delta}\,
   e^{-|\boldsymbol\Delta|^{2}/\ell_m^{2}}\,d^{2}\Delta,
   \qquad \ell_m=L/\sqrt m,

with the same aperture wavevector :math:`\mathbf q=-k\,\mathbf s_\perp` as the
deterministic transform. This is the same integral as the shifted-wavevector
form, evaluated in a
variable where it costs :math:`O(1)` in :math:`D/L`: :math:`C` carries no
far-field oscillation, the Gaussian confines the separation to a few
:math:`\ell_m`, and one :math:`C` array serves every retained order and every
requested direction (Ruze 1952, DOI 10.1007/BF02903409; Ruze 1966,
DOI 10.1109/PROC.1966.4784).

An absent ``aperture_physics`` block changes nothing at all — the same resolved
configuration, fingerprints, result bytes and logs as before.

The ``mmode`` solver runs blockages, support legs and Zernike surfaces; its
horizon-free harmonic path matches an independent direct sum for two legs with
a coma and a defocus mode to 3.8e-14 of the largest visibility (``lmax = 24``;
see :doc:`configuration`).

.. _stage2-beam-squint:

Beam squint
-----------

``beams.squint`` turns the scalar analytic beam into **two native-feed
samples of the same scalar pattern, oppositely displaced**, then composes
them back into the receptor's ``E`` factor. It follows the exact frequency
law rather than the small-angle approximation often quoted for it (J. M.
Uson and W. D. Cotton, `Beam squint and Stokes V with off-axis feeds
<https://arxiv.org/abs/0807.0026>`_, 2008). :doc:`configuration` gives the
five authored fields, their domains, and every rejection; this section gives
the physics.

The ``convention`` names the effect, and it must match the feed pair:

``cotton_uson_exact_v1`` (circular feeds, ``r``/``l``)
   The Uson-Cotton beam squint of an off-axis feed: the two circular hands
   point apart, leaking Stokes I into V.
``differential_pointing_exact_v1`` (linear feeds, ``x``/``y``)
   The X and Y beams pointed apart. On a linear receptor this leaks Stokes I
   into Q in the feeds' own frame (``XX != YY``; into Q and U on the sky when
   the feeds are rotated) and gives no V. This is this project's modelling
   choice, not a published law: no checked reference simulator models linear
   differential pointing, and using the same arcsine frequency law for it is
   an assumption. It does not model the offset-reflector cross-polarization of
   linear feeds (antisymmetric cross-polar lobes); a full-efield beam file on a
   fixed mount carries that effect.

A record whose convention does not match its ``positive_native_feed`` is a
``ConfigSemanticError`` (``beam.squint.convention_feed``).

.. code-block:: yaml

   beams:
     mode: analytic
     model:
       kind: circular_aperture
       taper: {kind: uniform}
     squint:
       default:
         convention: cotton_uson_exact_v1
         reference_frequency_hz: 1.5e8
         per_feed_offset_deg_at_reference: 2.0
         mechanical_feed_position_angle_deg: 35.0
         positive_native_feed: r

**Frequency law.** ``per_feed_offset_deg_at_reference`` is the displacement
:math:`\delta_{\rm ref}` of *one* hand at ``reference_frequency_hz``
:math:`\nu_{\rm ref}`, so the nominal pointing is the midpoint of the two
feeds and their total feed-to-feed separation is :math:`2\delta(\nu)`. The
exact scaling is

.. math::

   \delta(\nu) = \sin^{-1}\!\left[\frac{\nu_{\rm ref}}{\nu}\sin\delta_{\rm ref}\right],

evaluated as one binary64 expression at both beam-system load (a preflight
over every observation channel) and at evaluation time, so an argument the
preflight accepted cannot leave :math:`[-1, 1]` later. RadioSim rejects an
out-of-domain channel; it never clips a displacement, because a clipped value
would silently report a different telescope. The approximation
:math:`\delta \propto 1/\nu` is only this law's small-angle limit and is
never the production computation.

**Direction convention.** The squint direction is orthogonal to the
optical-axis/feed plane, not along the physical feed-location ray. Writing
the feed-ray unit vector as
:math:`\mathbf u_{\rm feed}(\beta) = \cos\beta\,\hat{\mathbf N} + \sin\beta\,\hat{\mathbf E}`,
the v1 handedness fixes the squint direction as that ray rotated a further
:math:`+\pi/2`:

.. math::

   \mathbf u_{{\rm squint},+}(\beta) =
   -\sin\beta\,\hat{\mathbf N} + \cos\beta\,\hat{\mathbf E} =
   \mathbf u_{\rm feed}(\beta + \pi/2).

The ``positive_native_feed`` label is evaluated at :math:`+\delta(\nu)` along
this direction and its basis partner (``x``/``y`` or ``r``/``l``, fixed by
the label pair) at :math:`-\delta(\nu)`; swapping the positive feed reverses
the sign of the leakage this produces (Stokes V for circular feeds, Stokes Q
for linear ones). Both evaluations are exact
great-circle (Rodrigues) rotations of the already pointing-transformed beam
direction about the horizontal axis
:math:`\hat{\mathbf a}_p = \sin\beta_{{\rm squint},p}\,\hat{\mathbf N}
- \cos\beta_{{\rm squint},p}\,\hat{\mathbf E}`, so that a rotation of
:math:`+\delta` about :math:`\hat{\mathbf a}_p` moves the beam-frame zenith
along :math:`+\mathbf u_{{\rm squint},+}`; the horizon gate stays on the true
topocentric altitude exactly as it does for a mispointed boresight.

**Feed angle in the body frame.** ``mechanical_feed_position_angle_deg`` is
the physical off-axis feed location as an angle in the dish's own body frame
(`Body frames`_): ``0`` is body North and the angle increases toward body
East. At the home orientation body North and East are local North and East,
so for an unpointed dish ``0`` is North and ``+90`` East, counterclockwise as
seen looking out along the boresight toward the sky. It is not
``receptors.*.feed_rotation_deg``, which is the electrical receptor-axis
convention used to build ``C`` and cannot rotate a physical feed
displacement. The displacement is applied in the body frame:

.. math::

   \beta_{{\rm feed},p} = \operatorname{wrap}\!\left(
   \beta_{\rm mechanical} + \nu_p\,\mathrm{alt}_{b,p}\right),
   \qquad
   \beta_{{\rm squint},p} = \operatorname{wrap}\!\left(
   \beta_{{\rm feed},p} + \pi/2\right).

A feed bolted to the dish keeps its body angle wherever the dish points, so
**no parallactic term enters**: the body frame already carries the dish's turn
on the sky, and adding the boresight parallactic angle would count it twice.
An unpointed alt-az dish therefore squints exactly like a fixed one, and the
zenith is not special.

:math:`\nu_p` is the Nasmyth coefficient: ``+1`` for ``alt-az+nasmyth-r``,
``-1`` for ``alt-az+nasmyth-l``, ``0`` otherwise; :math:`\mathrm{alt}_{b,p}`
is the boresight altitude. A Nasmyth receiver sits in the cabin, which turns
with the azimuth platform but not with the elevation structure, so a feed
fixed in the cabin turns against the dish by the elevation, and
:math:`\beta_{\rm mechanical}` is its body angle at zero elevation. The
sign was verified from first principles: a cabin dipole is ray-traced back
through the flat tertiary on the elevation axis (sending the beam to the
right of an observer behind the dish looking out along the boresight, for
``-r``; to the left, for ``-l``) and the two dish mirrors. Over 1600
random cases per side (400 pointings and latitudes for each of four feed
angles) its body angle minus :math:`\nu_p\,\mathrm{el}` was constant to
8.9e-16 rad and its sky position angle minus
:math:`\psi + \nu_p\,\mathrm{el}` to 1.8e-15 rad (the receptor frame's
``az_za`` law); with the opposite sign the spread was 1.76 rad. Squint and the receptor frame read :math:`\nu_p` from the one table
``radiosim.core.jones.parallactic.MOUNT_FACTORS``. A receiver on the dish
itself is labelled ``alt-az``, not Nasmyth.

**Factorization.** Writing the two displaced native-feed voltage samples as
:math:`D_b = \operatorname{diag}(b_0, b_1)`, the physical local response is
:math:`D_b C P`. RadioSim's chain stays fixed at ``C E P``
(:doc:`jones_matrices`), so squint is folded into ``E`` rather than into a
new chain position:

.. math::

   E = C^\dagger D_b\,C, \qquad C E = D_b C.

``E`` is **generally full** in RadioSim's sky-side space once squint is
enabled — the old scalar-only ``E`` is retired for a squint-carrying antenna
— including for a rotated linear receptor. The one exception is exact: for
*any* circular receptor :math:`C = S\,R(\chi)`, and any :math:`b_0 \ne b_1`,

.. math::

   E = C^\dagger \operatorname{diag}(b_0, b_1)\, C =
   \frac{b_0 + b_1}{2}\, I_2 - \frac{b_0 - b_1}{2}\, \sigma_y,

independent of :math:`\chi`, whose diagonal entries are exactly equal and
which commutes exactly with every real rotation because
:math:`R(\theta) = \exp(i\theta\sigma_y)`. A circular receptor's squint is
therefore still physically present — :math:`|E_{01}| = |b_0 - b_1|/2 > 0` —
but it is unable to make ``C E P`` and ``C P E`` differ; only a rotated
*linear* receptor makes the chain order observable.

**Precision and scope.** Displacement geometry (the feed ray, the squint
rotation, and the boresight computation) is binary64 throughout, matching
``DirectionBatch`` and the accepted pointing rotation. The two feed samples,
the receptor matrix ``C``, and the ``E`` composition are evaluated at the
resolved beam dtype and never narrow through ``complex128`` when that dtype
is wider. ``beams.squint`` is accepted only on the analytic beams mode: a
measured BeamFITS pattern may already contain the physical feed displacement,
and the accepted scalar subset carries no metadata by which RadioSim could
prove it does not, so every ``shared_fits``, ``per_antenna_fits``, and
``mixed`` document that also carries a squint block is rejected. An antenna
without squint keeps today's byte-identical response, call surface, and
result.

Offset-reflector cross-polarization
-----------------------------------

``beams.model.offset_reflector`` adds, to a ``circular_aperture`` beam, the
cross-polarization an offset paraboloid generates when its balanced feed is
tilted from the parent axis (T. S. Chu and R. H. Turrin, IEEE Trans.
Antennas Propag. 21, 339, 1973; A. W. Rudge and N. A. Adatia, Proc. IEEE 66,
1592, 1978). This is level L3 of owner decision D18.

.. code-block:: yaml

   beams:
     mode: analytic
     model:
       kind: circular_aperture
       taper: {kind: gaussian, edge_taper_db: 12.0}
       offset_reflector:
         convention: adatia_rudge_squint_equivalent_v1
         system: single_offset
         focal_length_m: 14.0
         feed_tilt_deg: 31.67
         aperture_centre_offset_m: 8.4
         offset_direction_position_angle_deg: 30.0

Every field is required.

- ``system``: ``single_offset`` (``focal_length_m`` and ``feed_tilt_deg``
  describe the parent paraboloid) or ``dual_offset_equivalent_paraboloid``
  (they describe the equivalent paraboloid of an offset dual-reflector system,
  W. V. T. Rusch et al., IEEE Trans. Antennas Propag. 38, 1141, 1990). Both
  use the same formula. A Mizuguchi-compensated pair has zero equivalent tilt,
  so its block would be the identity and is rejected; write such a pair as an
  ``offset_dual_reflector`` beam instead.
- ``feed_tilt_deg``: the angle between the feed axis and the parent axis,
  positive toward the aperture centre, nonzero and inside (-90, 90). A feed
  aimed at the rim bisector has
  ``theta_0 = (theta_U + theta_L)/2`` with
  ``tan(theta_{U,L}/2) = (h_c +/- D/2)/(2F)``.
- ``aperture_centre_offset_m``: ``h_c``, the distance of the projected
  aperture centre from the parent axis. ``D`` is the antenna diameter.
- ``offset_direction_position_angle_deg``: the direction from the parent axis
  toward the aperture centre in the aperture plane, North through East in the
  dish body frame, looking out along the boresight.

**The model.** A balanced feed's aperture field is its polarization turned by
an angle ``tau`` that is, to first order, ``kappa y`` with
``kappa = sin(theta_0)/(2F)`` and ``y`` the aperture coordinate perpendicular
to the plane of symmetry. A circular feed then sees a linear aperture phase,
so the two hands are the authored pattern ``P`` displaced in opposite
directions by

.. math::

   \sin\delta = \frac{\lambda \sin\theta_0}{4\pi F}

(Duan and Rahmat-Samii, IEEE Trans. Antennas Propag. 39, 612, 1991, as
printed in J. M. Uson and W. D. Cotton, arXiv:0807.0026, Eq. 1; the same
formula as :math:`\sin\theta_s = \sin\theta_0/(2Fk)` in T. Cwik and V.
Jamnejad, TDA Progress Report 42-128, 1997). The convention literal is named
after N. A. Adatia and A. W. Rudge, "Beam squint in circularly polarised
offset-reflector antennas", Electron. Lett. 11(21), 513, 1975
(doi:10.1049/el:19750396), whose abstract announces a simple squint formula
for this case; their text could not be read for this release, so the formula is
cited from the two sources above. With the (E)VLA equivalent paraboloid
(:math:`F_{eq} = 59.1` m, :math:`\theta_0 = 58.8^\circ`) it gives 50.87 arcsec
per hand at 1.4 GHz, Uson and Cotton's 237.56 arcsec per metre of wavelength.
``R`` toward
position angle ``phi_off + 90 deg`` and ``L`` toward ``phi_off - 90 deg``,
with RadioSim's receive phase ``exp(+i k x.s)`` and rows
``R = (N + iE)/sqrt 2``, ``L = (N - iE)/sqrt 2``. ``E`` is the squint
composition with the circular pair, whatever the receptor basis:

.. math::

   E = C_c^\dagger \operatorname{diag}(P_R, P_L)\, C_c
     = a\,I_2 + b \begin{pmatrix}0 & 1\\ -1 & 0\end{pmatrix},
   \quad a = \tfrac{P_R + P_L}{2},\ b = \tfrac{i(P_R - P_L)}{2}.

For linear receptors ``b`` is the cross-polar lobe pair: zero in the plane of
symmetry, opposite in sign across it, in quadrature with the co-polar beam,
largest near the half-power points. For circular receptors the same ``E`` is
a beam squint. In both, an unpolarized source off boresight gains Stokes V.
``E`` commutes with every rotation of the tangent pair, so it is the same in
every receptor frame and commutes with ``P``; the block therefore needs no
receptor input and is accepted on every mount, unlike the full-efield subset.
The plane of symmetry is fixed to the dish, so no Nasmyth term enters.

**Validity.** Geometric optics, a balanced feed (its own cross-polarization
is ``jones.D``), and ``tau`` linear in ``y``. The load computes the exact
geometric-optics ``tau`` over the antenna's aperture and refuses a geometry
whose relative departure ``max|tau - kappa y| / max|kappa y|`` exceeds 0.1
(``OffsetReflectorError``). The bound limits the departure of ``tau`` from
its linear part, not where the feed points, and the accuracy below holds for a
feed aimed at the rim bisector. Against a physical-optics integration of the
exact geometric-optics aperture field (19 geometries, F/D 0.25 to 1.0,
clearance 0 to 0.3 D, 12 dB Gaussian feed taper, every feed aimed at the rim
bisector), the 10 geometries the bound accepts kept the squint angle within
1.71 % and the peak cross-polar level within 0.12 dB. For feeds the bound
accepts but that are not aimed at the bisector the squint error is larger: on
six such geometries at D = 40 lambda (F/D 0.5 to 1.0, tilts 20 to 45 degrees)
the physical-optics squint differed from the formula by -3.07 % to +2.54 %,
against -0.25 % to -1.68 % for four bisector-aimed ones with the same code,
and the row-29 verification measured -4.0 % to -4.5 % for three others with an
independent integration;
at F/D 1 with a clearance of 0.1 D the peak cross-polar level is -28.25 dB
(PO) against -28.23 dB (closed form), and at F/D 0.6 with no clearance
-22.38 dB against -22.31 dB. The co-polar pattern is the authored symmetric
beam: the offset dish's asymmetric illumination is not modelled, and the
illumination models do not take the block. For two-mirror dishes
:ref:`offset-dual-reflector` traces the whole aperture field.

**Exclusions.** An antenna may not carry both the block and ``beams.squint``
(the same mechanism twice; ``OffsetReflectorError``), and
``execution.simulator: mmode`` refuses the block
(``mmode_offset_reflector``). A document without the block keeps its
handlers, cube and fingerprints.

.. _offset-dual-reflector:

Offset dual reflectors, conic and shaped
----------------------------------------

``beams.model.kind: offset_dual_reflector`` is an unblocked offset Gregorian
or Cassegrain pair, as on MeerKAT (unshaped), SKA-Mid and the ngVLA (shaped).
RadioSim traces the feed's rays over both mirrors in geometrical optics and
transforms the field they leave on the aperture.

.. code-block:: yaml

   beams:
     mode: analytic
     model:
       kind: offset_dual_reflector
       convention: geometrical_optics_aperture_field_v1
       system: gregorian                    # or cassegrain
       main_focal_length_m: 7.2
       aperture_centre_offset_m: 9.1
       offset_direction_position_angle_deg: 180.0
       subreflector_eccentricity: 0.28959   # < 1 gregorian, > 1 cassegrain
       interfocal_distance_m: 1.25
       subreflector_axis_angle_deg: 56.365  # beta
       feed_axis_angle_deg: 88.410          # alpha
       subreflector_half_angle_deg: 55.0
       feed: {kind: gaussian, edge_taper_db: 16.0}
       compensation: {kind: mizuguchi_dragone, max_equivalent_tilt_deg: 0.01}
       shaping: {kind: uniform_gaussian, edge_taper_db: 12.0, uniform_radius_fraction: 0.5}

The example is an 18 m dish (``instrument.default_diameter_m: 18.0``) with the
7.2 m focal length, 9.1 m offset and 55 degree cone of ngVLA Antenna Memo 4
(S. Srikanth, 2019); the eccentricity and angles were solved here for a
compensated pair whose cone fills the rim. Every field is required.

**Geometry.** All in the plane of symmetry; the antenna diameter ``D`` is the
diameter of the projected aperture.

- ``aperture_centre_offset_m``: from the main axis to the aperture centre.
  ``offset_direction_position_angle_deg`` is that direction, North through East
  in the dish body frame, looking out along the boresight.
- ``interfocal_distance_m``: from the main focus to the feed (the conic's
  ``2c``). ``subreflector_axis_angle_deg`` (``beta``) tilts that line from the
  main axis, positive when the feed lies on the far side of the main axis from
  the aperture centre.
- ``feed_axis_angle_deg`` (``alpha``): from that line to the feed axis, signed so
  that a compensated pair obeys the condition below.
- ``subreflector_half_angle_deg``: the half angle of the feed cone the
  subreflector fills. This states its size. For conic surfaces light reaches
  the aperture inside this cone and inside the main rim, whichever is smaller;
  for shaped ones the cone is mapped onto the rim.

**Feed.** A balanced (Huygens) feed: ``gaussian`` with ``edge_taper_db`` of power
at the cone edge, or ``cosine_power`` with the voltage ``cos(psi)^exponent``. The
feed's own cross-polarization is ``jones.D``.

**Compensation.** The pair acts as one paraboloid of focal length
:math:`F\,|1-e^2|/|1+e^2-2e\cos\beta|`. Its axis is the feed axis, and the
geometric cross-polarization of the offset is zero, when

.. math::

   \tan\frac{\alpha}{2} = \frac{1+e}{1-e}\,\tan\frac{\beta}{2}

(Mizuguchi et al. 1976; Dragone 1978; printed in arXiv:1311.1879, Eq. 2.1, whose
design, ``e = 0.2714``, ``beta = 35.4``, ``alpha = 58.2`` degrees, meets it to the
printed digit). ``compensation`` says what the document means:
``mizuguchi_dragone`` refuses a feed axis more than ``max_equivalent_tilt_deg``
from the compensated one and names the angle needed; ``not_claimed`` uses the
authored angle. Either way the response is traced, never assumed to be zero.

**Shaping.** ``conic`` keeps the mirrors as authored. ``uniform`` and
``uniform_gaussian`` reshape both so that the aperture *power* density is 1, or 1
inside ``uniform_radius_fraction`` :math:`r_q` of the radius and
:math:`10^{-(T/10)\,[(q-r_q)/(1-r_q)]^2}` outside it, with ``T = edge_taper_db``.
This is the hybrid distribution of D. I. L. de Villiers and R. Lehmensiek (URSI
Radio Sci. Lett. 3, 2021, Eq. 2) with :math:`b_q = T\ln 10/10`. RadioSim solves
the two surfaces: equal paths make the aperture phase uniform, and conservation
of power in each ray tube fixes the rest (the Monge-Ampere problem of A. R. Assis
et al., J. Microw. Optoelectron. Electromagn. Appl. 19, 177, 2020). The usual
shortcut maps feed cones to concentric aperture circles; on an offset pair that
relaxes a condition real surfaces must obey (V. Galindo-Israel et al., TDA
Progress Report 42-100, 1990), so it is not used. The solved pair must meet the
prescribed density to 1e-3 (power-weighted RMS) and the rim to 1e-4 of the
radius, or the load stops with ``DualReflectorError``. The density bound is an
RMS, so at single points of the aperture a pair that meets it can be further off
than 1e-3. On two wide-angle designs
(18 m and 15 m, cones 55 and 58 degrees, feed edge 12 and 16 dB) the ``uniform`` and
``r_q = 0`` cases reached 3e-8 or better and ``r_q = 0.5`` 5e-4.

Shaping gives part of the cross-polarization back. The compensation belongs to
the conics, and the shaped surfaces are not conics. On the 18 m example with a
16 dB feed the aperture field turns by up to 2.2 degrees for the prescription
above and 4.5 degrees for ``uniform``; the peak cross-polar response of
``uniform`` is -29.5 dB.

**Response.** A balanced feed's aperture field is its polarization turned by an
angle :math:`t`, the same for both ports, so

.. math::

   E = a\,I_2 - c \begin{pmatrix}0 & 1\\ -1 & 0\end{pmatrix},\quad
   (a, c) = \frac{\int A\,(\cos t, \sin t)\,e^{+ik\,\mathbf s\cdot\mathbf u}\,dA}
                {\int A\,dA},

the form of the offset-reflector block: it commutes with every rotation of the
tangent pair and works on every mount and in every receptor frame. The
normalization is the in-phase aperture sum, so a turned field shows a boresight
response just below 1 and spilled power is not in ``E``. Where the offset block
keeps only the linear part of :math:`t` around an authored symmetric beam, this
model traces the whole field, its asymmetric illumination included.
``radiosim.core.beam.dual_reflector.describe_offset_dual_reflector`` returns the
equivalent focal length and tilt, the largest turn, the subreflector width and
the shaping errors.

**Checks.** Against a separate ray trace in plain vectors the aperture points
agree to 2e-14 m and the polarization to 1e-15; the response of a tilted pair
agrees with a brute-force integration of that trace to 2e-13; a compensated pair
whose cone fills the rim equals ``numerical_illumination`` at the equivalent
focal ratio to 6e-12.

.. _where-geometrical-optics-stops:

Where geometrical optics stops
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Rays know nothing of the wavelength. What they leave out is diffraction at the
subreflector, and it is not small. A two-stage physical-optics integration (feed
to subreflector currents to main-reflector currents to far field) of the 18 m
geometry was compared with this model once, while the model was written. That
integration has no edge (PTD) currents and no direct feed spillover, and its
script is not part of the repository or its tests, so the table is a one-off
measurement to size the effect, not a checked result:

.. list-table:: Physical optics (PO) against this model (GO)
   :header-rows: 1

   * - Pair
     - Subreflector width
     - Boresight power, PO/GO
     - Largest \|co\| difference
     - Peak cross-polar, GO / PO
   * - Compensated conic, 12 dB feed
     - 5 wavelengths
     - 0.870
     - 0.095
     - none / -29.7 dB
   * -
     - 10
     - 0.902
     - 0.065
     - none / -35.3 dB
   * -
     - 20
     - 0.928
     - 0.042
     - none / -41.2 dB
   * -
     - 40
     - 0.948
     - 0.028
     - none / -47.2 dB
   * - Conic, feed 8 degrees off, 45 degree cone
     - 5
     - 0.860
     - 0.099
     - -35.4 / -29.8 dB
   * -
     - 40
     - 0.944
     - 0.029
     - -35.4 / -35.4 dB
   * - Shaped ``uniform``, 16 dB feed
     - 5
     - 0.823
     - 0.113
     - -29.5 / -28.1 dB
   * -
     - 40
     - 0.955
     - 0.023
     - -29.5 / -29.4 dB

The differences are of boresight-normalized voltages within 4 ``lambda/D`` of
boresight on the two principal planes. Published work finds the same order: for
a 15 m shaped SKA design with a 4 m subreflector, geometrical optics missed the
PO + PTD aperture efficiency by 3 to 9 % and the first sidelobe by 2 to 7 dB on
average between 0.35 and 1.05 GHz (D. I. L. de Villiers et al., EuCAP 2015,
table I).

What this model covers, and what must come in as a file:

- **Here:** the aperture amplitude, its asymmetry, the uniform phase, and the
  geometric cross-polarization, for conic and shaped unblocked pairs. The model
  is good to a few per cent of the beam peak once the subreflector is some tens of
  wavelengths across.
- **A** :ref:`full-efield BeamFITS file <stage3-full-efield>` **from a physical-optics or
  full-wave solver:** subreflector and rim diffraction, so any cross-polarization
  below the PO column above and any sidelobe better than a few dB; spillover past
  the subreflector and the main reflector, and subreflector extensions; struts
  and partly blocked apertures; feed and subreflector interaction (the frequency
  ripple); a feed that is not balanced beyond ``jones.D``, or off the focus.

RadioSim contains no such solver. It does not refuse an electrically small dish:
the table is the guide.

**Refusals.** ``DualReflectorError`` at load (and in ``radiosim validate``): a
false compensation claim; a feed or subreflector in front of the aperture (for
an on-axis pair use ``numerical_illumination`` with ``cassegrain``); rays that
miss; a prescription no surface pair meets; ``beams.squint`` on the same antenna.
``aperture_physics`` and the Ruze power diagnostic are refused as for any beam
without a circular pupil profile, and ``execution.simulator: mmode`` refuses the
model (``mmode_offset_dual_reflector``).

**Cost.** A shaped pair takes a few seconds to solve, once per antenna diameter.
The transform integrates the aperture for every direction: cost grows as
``(D sin(theta)/lambda)^2``, so near-boresight sources are cheap and an all-sky map
at large ``D/lambda`` is slow.

.. _beamfits-time-convention:

Time convention of complex BeamFITS samples
-------------------------------------------

A complex beam sample is a phasor, and its phase has a meaning only together
with the sign of the time dependence it was computed for. BeamFITS has no field
for that sign, so RadioSim asks for it:

.. code-block:: yaml

   beams:
     mode: shared_fits
     beam:
       kind: fits
       angular_interpolation: bilinear
       path: beams/shared.beamfits
       time_convention: exp_plus_i_omega_t   # or exp_minus_i_omega_t

.. list-table::
   :header-rows: 1

   * - ``time_convention``
     - A delay :math:`\tau` is stored as
     - RadioSim
   * - ``exp_plus_i_omega_t``
     - :math:`\exp(-i\omega\tau)`
     - uses the samples as stored (its own convention)
   * - ``exp_minus_i_omega_t``
     - :math:`\exp(+i\omega\tau)`
     - conjugates the samples when it loads the file

There is no default. Use what the program that computed the beam documents. If
the file keeps a delay of the antenna, its phase falls with frequency under the
first and rises under the second.

A file with any nonzero imaginary part, in any stored channel, is refused
without the field (``BeamTimeConventionError``). A file whose samples are all
real is refused **with** it: both readings are the same beam, so the setting
would never be read, and stating one suggests phases the file does not hold.
Both are decided when the file is loaded, so ``radiosim validate``, which reads
no beam file, cannot report them.

**What known files hold.** The MWA beams pyuvdata builds and FEKO ``.ffe``
exports are ``exp_plus_i_omega_t``. pyuvdata writes an MWA beamformer delay as
:math:`\exp(-2\pi i\nu\tau)`, and FEKO leaves the factor
:math:`e^{-j\beta R}/R` out of its far fields, which is an outgoing wave only
under that convention; pyuvdata keeps the phases of a FEKO file as they are. The
HERA file ``HERA_NicCST.beamfits`` probably holds the same one. That rests on a
crude physical-optics fit out to 60 degrees from the zenith, which leaves 0.26
of the power unexplained for the samples as stored and 0.37 for their
conjugates; no statement by CST was found.

**Which simulator each reading reproduces.** matvis and pyuvsim read the same
file without asking, and they read it differently:

.. list-table::
   :header-rows: 1

   * - ``time_convention``
     - Same beam phase as
     - Voltage of an antenna at :math:`x` with stored sample :math:`A`
   * - ``exp_plus_i_omega_t``
     - matvis
     - :math:`A\,\exp(+i k\,x\cdot s)`
   * - ``exp_minus_i_omega_t``
     - pyuvsim
     - :math:`A\,\exp(-i k\,x\cdot s)` in pyuvsim; RadioSim uses its conjugate

A wave from direction :math:`s` reaches a receiver displaced by :math:`d` earlier
by :math:`d\cdot s/c`, whether the displacement is written in the antenna layout
or in the phase of the beam. The two phases must therefore carry the same sign,
and the sign a simulator gives the antenna positions fixes the files it is right
for: matvis for ``exp_plus_i_omega_t`` files, pyuvsim for ``exp_minus_i_omega_t``
ones. Choose the reading from the file, not by matching a simulator: pyuvsim
applies the conjugate beam phase to the MWA and FEKO files above.

Measured with the dipoles of one antenna moved by 0.64 m, once in the layout and
once in the beam file (unpolarized sky, 100 to 145 MHz, half-degree grid):
matvis 1.3.3 and RadioSim's plus reading give the two descriptions the same
visibilities to 1.9e-5 for the ``exp_plus_i_omega_t`` file and differ by 1.86
times the largest one for the other file. pyuvsim 1.4.2 and the minus reading do the reverse.
With two different complex beams on a one-degree grid and cubic interpolation in
both codes, the minus reading agrees with pyuvsim 1.4.0 to 7e-10 in all four
correlations, after the plain conjugation the file writers apply.

The reading changes only the beam phase. With a full-efield file of real crossed
dipoles, where no ``time_convention`` applies, pyuvsim 1.4.0 still gives Stokes V
the opposite sign to RadioSim's cube after that plain conjugation (one source);
the short-dipole comparison above uses the Hermitian conjugate, which hides it.

The wrong reading is not a small error. With a scalar file that delays one
antenna of a baseline by 1.7 ns, it changes the visibilities at 100 to 130 MHz by
up to 1.97 times their largest value. With a full-efield file of two dipoles
whose outputs have gains of magnitude 0.25 to 1 and delays of 0 to 1.7 ns, shared by both
antennas, it changes them by 0.22 of the largest value for a partly polarized
source. One scalar file shared by two antennas that point alike cancels its own
phase, but the loader sees a file, not a baseline, and asks all the same.

The conjugation is part of loading the beam, so both solvers get the same beam.
It applies to BeamFITS samples alone: the analytic models, including their
aperture phases, are defined in RadioSim's convention.

.. _stage3-full-efield:

Full-efield BeamFITS
--------------------

``normalization: uvbeam_peak_common_v1`` reads the **complete complex**
``data_array`` of the same ``beam_type: efield`` file the scalar ``peak``
subset reads only the diagonal of. :doc:`configuration` gives the authored
field, the strict file contract, and every rejection; this section gives the
physics.

.. code-block:: yaml

   beams:
     mode: shared_fits
     beam:
       kind: fits
       angular_interpolation: bilinear
       path: beams/shared.beamfits
       normalization: uvbeam_peak_common_v1
       time_convention: exp_plus_i_omega_t   # required of complex samples

**Two subsets, not a widening.** The literal names an accepted *interpretation*
of the committed bytes, not an operation applied to them: RadioSim renormalizes
nothing under either value. A file the scalar subset accepts is generally
rejected by the full-efield subset — its zenith row does not satisfy the
de-spin predicate below once the two vector components are read — and a
full-efield file is generally rejected by the scalar subset. The two literals
therefore name two readings of one file format rather than a repair of one by
the other.

**Solver exports.** A CST or similar export is labelled ``physical`` and holds
its zenith row only to about ``1e-4`` of its scale, so it fails both the unit
peak and the de-spin predicate below. ``file_normalization: physical`` and
``zenith_row_tolerance`` accept it by preparing RadioSim's private copy: the
``za = 0`` row becomes :math:`\bar J R(az_{uv})`, with :math:`\bar J` the
azimuth mean of the de-spun row, and each channel is then divided by its
full-stored-grid maximum. ``file_normalization: solid_angle`` applies the same
division to a file normalized by its beam solid angle. :doc:`configuration`
gives the fields, and the
:ref:`files that stay refused <beamfits-refused-variants>`.

**Basis conversion.** pyuvdata stores an ``az_za`` E-field beam as two vector
components per feed, azimuth first and zenith angle second. RadioSim converts
them into the beam-frame sky tangent pair with the fixed real orthogonal
*constant*

.. math::

   M = \begin{pmatrix}0 & 1\\ -1 & 0\end{pmatrix},
   \qquad \det M = +1,
   \qquad
   J_{\rm native}[f, c] = \sum_a \mathrm{data}[a, f]\, M[a, c],

so that :math:`J_{\rm native}[f, 0] = -E_\theta` and
:math:`J_{\rm native}[f, 1] = +E_{\mathrm{az_{uv}}}`: :math:`J_{\rm native}`
acts on the **mixed-sign** beam-frame pair
:math:`(\mathbf t_0, \mathbf t_1) = (-\hat{\mathbf e}_\theta,
+\hat{\mathbf e}_{\mathrm{az_{uv}}})`, where :math:`\mathbf t_0` points from
the direction toward the beam-frame zenith. The mixed sign is structurally
necessary: :math:`\hat{\mathbf N}\times\hat{\mathbf E} = -\hat{\mathbf r}`
while :math:`\hat{\mathbf e}_\theta \times
\hat{\mathbf e}_{\mathrm{az_{uv}}} = +\hat{\mathbf r}`, so only the
mixed-sign pair carries the handedness of the sky's :math:`(\hat{\mathbf N},
\hat{\mathbf E})` and the two are related by a *proper* rotation.
:math:`M` is constant, orthogonal, **antisymmetric** with
:math:`M^{\mathsf T} = -M`, and proper, so the conversion preserves total
field power exactly, introduces no reflection into the chain, and leaves every
complex phase in the data; direction geometry is binary64 throughout. The
accepted direction mapping ``az_uv = (pi/2 - az_radiosim) mod 2*pi`` is
unchanged and still fixes only *where* the pattern is sampled.

**The sky frame.** The coherency every source carries is stated in the
**celestial** tangent pair :math:`(\hat{\mathbf N}, \hat{\mathbf E})` at
its direction — the operational apparent North/East basis that catalogue
``Q``/``U`` are transported into. Its pole :math:`\mathbf p` is the Celestial
Intermediate Pole in topocentric (East, North, Up) for the ``rime`` solver, and
:math:`(0, \cos\phi, \sin\phi)` at geodetic latitude :math:`\phi` for the
``mmode`` solver, which states its sky against that pole; the result does not
depend on which, because both sides use the same one. The full-efield ``E``
therefore carries the per-direction frame change from that pair into the
beam-frame pair:

.. math::

   \mathbf t_c = \sum_k R(\psi)_{ck}\,\mathbf u_k,
   \qquad (\mathbf u_0, \mathbf u_1) = (\hat{\mathbf N}, \hat{\mathbf E}),
   \qquad
   \psi(s) = \operatorname{atan2}\!\big(\mathbf b\cdot\hat{\mathbf E},\;
   \mathbf b\cdot\hat{\mathbf N}\big),

with :math:`R(x) = [[\cos x, \sin x], [-\sin x, \cos x]]` and
:math:`\mathbf b` the beam frame's own zenith. Without a pointing offset
:math:`\mathbf b` is the local zenith and :math:`\psi` is exactly the
parallactic angle (the position angle of the zenith, North through East).
With a ``beams.pointing`` offset :math:`\mathbf b` is the tilted boresight,
the direction is sampled in the rotated beam frame and the celestial pole is
carried into that same frame, so the beam's polarization basis rotates
**rigidly** with its pattern. In beam-frame coordinates
:math:`(a, A)` and with the pole :math:`(p_E, p_N, p_U)` expressed in the beam
frame,

.. math::

   \psi = \operatorname{atan2}\!\big(p_E\cos A - p_N\sin A,\;
   p_U\cos a - \sin a\,(p_E\sin A + p_N\cos A)\big),

after the common positive factor :math:`\cos a` is cancelled. A ground-fixed
dipole along :math:`\mathbf d_f` then delivers exactly
:math:`v_f = \mathbf d_f\cdot\mathbf E_{\rm field} =
\sum_k (J_{\rm native} R(\psi))_{fk}\, e_k`, which is the first-principles
oracle the gating tests hold the whole public path to. The rotation belongs to
``E``, not to ``P``: ``P`` is the identity for the ``fixed`` and unspecified
mounts, and a full-efield beam on any other mount is rejected (see
:ref:`Full-efield beams and mounts <full-efield-beams-and-mounts>` below).

Ludwig's third definition (A. C. Ludwig, *The definition of cross
polarization*, IEEE Trans. Antennas Propag. **21**, 116, 1973, DOI
10.1109/TAP.1973.1140406) remains RadioSim's language for **diagnostics and
oracles**, and only there. With :math:`\varphi` measured from North through
East, the chain-basis to Ludwig-3 map is the *proper* rotation

.. math::

   S(\varphi) =
   \begin{pmatrix}-\cos\varphi & -\sin\varphi\\
   \ \ \sin\varphi & -\cos\varphi\end{pmatrix},
   \qquad \det S = +1,
   \qquad J_{\rm chain}\,S(\varphi) = J_{\rm L3},

so a co/cross oracle is mapped into the chain basis by :math:`S(\varphi)`
before it is compared with production.

**The zenith.** Coordinate azimuth is singular at the pole, and the chain
tangent pair *spins* with it while the physical response is one fixed map.
Requiring the converted ``za = 0`` row to be equal across azimuth would
therefore reject a perfectly valid file. What is single valued is the de-spun
matrix:

.. math::

   J(\mathrm{az_{uv}}) = J(\mathrm{az_{ref}})\,
   R(\mathrm{az_{uv}} - \mathrm{az_{ref}}),
   \qquad
   R(x) = \begin{pmatrix}\ \ \cos x & \sin x\\
   -\sin x & \cos x\end{pmatrix},

equivalently that :math:`J(\mathrm{az_{uv}})\,R(\mathrm{az_{uv}})^{\mathsf T}`
is constant across the row. A file whose de-spun zenith row is not constant
declares a physical matrix that depends on an arbitrary coordinate and is
rejected. At ``az_radiosim = 0`` the chain pair is exactly
:math:`-(\hat{\mathbf N}, \hat{\mathbf E})` — a genuinely common sign at
that one point — so the North/East tangent limit survives there.

The composed response is single valued through the zenith as well. As the
direction approaches the beam-frame zenith along azimuth :math:`A`,
:math:`\psi \to A + \pi - \operatorname{atan2}(p_E, p_N)`, linear in
:math:`A` with unit slope, so :math:`R(\psi)` exactly cancels the de-spin law's
:math:`R(\mathrm{az_{uv}})` (with :math:`\mathrm{az_{uv}} = \pi/2 - A`): every
azimuth label of the zenith yields one matrix, and at the zenith of an
unrotated pointing the stored :math:`-(\hat{\mathbf N}, \hat{\mathbf E})`
member is turned into the sky's own :math:`(\hat{\mathbf N},
\hat{\mathbf E})`.

**Azimuth-wrap continuity.** The azimuth axis is endpoint-excluded and closes
:math:`2\pi`, and the seam predicate is a **second** difference compared
against the interior maximum, not a first difference against one adjacent
sample. Only the second difference is scale-consistent: for a
twice-differentiable periodic row sampled at step :math:`h`, every
:math:`\Delta^2_k` equals :math:`h^2 J''(\xi_k)`, so seam and interior second
differences are the same order at every sampling density. The predicate is
:math:`|\Delta^2_0|_{\max} \leq 8\max_{k\ \rm interior}|\Delta^2_k|_{\max} +
(\mathrm{atol} + \mathrm{rtol}\cdot\mathrm{scale})`, evaluated per intrinsic
frequency and per zenith-angle row. It is deliberately not claimed to detect a
seam jump smaller than the row's own local curvature scale: on a coarse grid
such a jump is genuinely indistinguishable from smooth variation.

The stored ``basis_vector_array`` is **validated, never composed**: pyuvdata
3.2.1 builds the array it returns from ``numpy.ones`` and ``numpy.zeros`` and
discards the stored one, so RadioSim requires the committed array to be
exactly the native identity and then verifies that the returned array is that
identity too.

**Factorization.** :math:`J_{\rm native}\,R(\psi)` maps the incident
celestial tangent field to the file's own native feed voltages. RadioSim's
chain stays fixed at ``C E P`` (:doc:`jones_matrices`), so the file's response
is folded into ``E`` using the antenna's own resolved receptor matrix
:math:`C`:

.. math::

   E = C^{\dagger} J_{\rm native}\,R(\psi(s)), \qquad
   C\,E = J_{\rm native}\,R(\psi(s)).

The provenance records this as ``factorization_convention:
receptor_conjugated_celestial_native_efield_v2``.

That :math:`C` is read from the same resolved receptor set the chain's own
``C`` term is built from, so the two cannot disagree — which is why the file's
feed pair, feed angles and derived x-orientation must match **every** antenna
it is assigned to. A one-receptor antenna takes part with its one row
:math:`c` in place of :math:`C` and reads the file's row of the same label
(:doc:`jones_matrices`). ``E`` is generally full for both receptor bases and for a
rotated linear receptor, so ``C E P`` and ``C P E`` genuinely differ.

.. _full-efield-beams-and-mounts:

**Full-efield beams and mounts.** A full-efield file must declare
``mount_type: fixed``, and the composed ``E`` above is exact for a
ground-fixed antenna. An antenna assigned a ``uvbeam_peak_common_v1``
definition must therefore resolve to the ``fixed`` mount or carry no mount
metadata (every layout-file and known-telescope source); any other resolved
``mount_type`` is rejected during setup with ``FullEfieldMountError`` naming
the antenna and its mount. A rotating mount (``alt-az`` or either Nasmyth
hand) turns the dish against the ground-fixed pattern, which ``E`` cannot
express; an ``equatorial`` mount claims feeds that track the sky, which a
ground-fixed beam file contradicts. The receptor frame (``receptors.frame``)
never rotates a full-efield antenna: its ``E`` already maps the celestial pair
into its own feed frame. Rejection rather than silently
dropping one rotation is deliberate: neither ``P`` nor ``E`` alone can
represent both a tracking mount and a ground-fixed efield pattern.

**Cross-polar diagnostic.** The intrinsic cross-polarization ratio of the
accepted :math:`J_{\rm native}` follows Carozzi and Woan's polarimetric
definition (T. D. Carozzi and G. Woan, *A fundamental figure of merit
for radio polarimeters*, IEEE Trans. Antennas Propag. **59**,
2058, 2011, DOI 10.1109/TAP.2011.2143664): from the singular values
:math:`\sigma_{\max} \ge \sigma_{\min}` and
:math:`\kappa = \sigma_{\max}/\sigma_{\min}`,

.. math::

   \mathrm{IXR} = \left(\frac{\kappa + 1}{\kappa - 1}\right)^{2},
   \qquad
   \mathrm{IXR}_{\rm dB} = 10\log_{10}\mathrm{IXR}.

It is a **diagnostic and never a configuration field, a public method, or a
result record**: an exactly unitary-scaled matrix has infinite IXR and a
degenerate one has none, so RadioSim classifies the matrix by a fixed relative
tolerance and reports the derived numbers only where they are finite and well
defined, rather than writing an infinity or a ``NaN`` into any output.

**Scope and exclusions.** ``beams.squint`` (:ref:`stage2-beam-squint`) and
``beams.aperture_physics`` (:ref:`stage1-aperture-physics`) are accepted only
on the ``analytic`` beams mode, so neither can be combined with either
BeamFITS subset. That exclusion is deliberate for squint in particular: a
measured pattern may already contain the physical feed displacement, and no
BeamFITS metadata lets RadioSim prove it does not, so applying the analytic
Cotton/Uson displacement to a measured file would double-count it (J. M. Uson
and W. D. Cotton, `Beam squint and Stokes V with off-axis feeds
<https://arxiv.org/abs/0807.0026>`_, 2008). The full-efield subset is one
antenna's element response: it is not a station, array-factor, or
mutual-coupling model, and it says nothing about near-field or Fresnel-regime
behaviour. An antenna reading a ``peak`` file keeps today's byte-identical
scalar response, fingerprints, and result.

HEALPix sampling advice
-----------------------

Each loaded analytic handler stores its conservative voltage feature scale at
every exact observation frequency. For a circular or illumination aperture the
scale is :math:`\lambda / D`; rectangular and elliptical models use their
largest effective dimension.

An accepted azimuth/zenith-angle BeamFITS handler instead stores twice the
smallest validated native-grid angular spacing. This
``native_grid_representation_bound`` describes the sampled/interpolated
representation that RadioSim can evaluate. It is not a measured FWHM, a
physical beam bandwidth, or proof that the source beam was adequately sampled.

For every selected canonical baseline :math:`(p,q)` and exact observation
frequency :math:`\nu`, RadioSim forms the shortest period of the voltage product,

.. math::

   s_{pq}(\nu) = \left(k_p(\nu) + k_q(\nu)\right)^{-1},

from the highest angular frequency :math:`k` of each voltage pattern, in cycles
per radian. A voltage pattern is the transform of its aperture, which reaches
half a diameter from the centre, so an analytic handler has
:math:`k = D / 2\lambda` and two equal dishes give :math:`s_{pq} = \lambda / D`.
A BeamFITS handler has the reciprocal of its stored grid scale.

Only baselines retained by baseline selection participate. The minimum
therefore accounts for analytic aperture differences, different or shared FITS
handlers, and mixed analytic/FITS products. An autocorrelation uses the same
formula; an auto-only selection evaluates every selected auto. Stable
selected-baseline order followed by exact frequency order breaks ties.

The fringe of a baseline has the period :math:`\lambda / |b_{pq}|`. The
integrand is the voltage product times the fringe, so their angular frequencies
add:

.. math::

   t_{pq}(\nu) =
   \left(s_{pq}(\nu)^{-1} + |b_{pq}| / \lambda\right)^{-1},

with no fringe term on an autocorrelation.

The advice takes an accuracy target :math:`\epsilon`, the largest acceptable error
of the pixel sum as a fraction of the autocorrelation of a uniform sky as bright
as the brightest direction. The pixel scale :math:`p` (the square root of the pixel
area) must satisfy three conditions, and
``BeamSamplingRequirement.limiting_condition`` names the tightest:

``aliasing``
   :math:`p \le t_{pq} / 2`. Below 1.1 to 1.3 pixels per :math:`t_{pq}` the sum
   aliases and the error jumps from about 1e-3 or less to order one. That range
   covers, with no map pole in the beam, all 18 circular aperture pairs tried
   (1 to 28 wavelengths, uniform and 10 dB Gaussian taper, two unequal pairs)
   at NSIDE 64 and 96, at errors of 3e-3 to 3e-2. Counting the beam product as
   :math:`\lambda / 2D`, or the beam and fringe in quadrature or by their
   larger one, spreads the same cliff by a factor of 1.3 to 1.9 instead of 1.2.
   Sky structure adds its own frequency, and two pixels leave room for 0.3
   cycles per pixel.

``grid_pole``
   :math:`p \le s_{pq} \sqrt{\epsilon / 0.6}`. At the two poles of the map grid
   the sum is off by about a third of a pixel times the integrand there. For an
   autocorrelation with the pole at boresight this is
   :math:`0.27\,(p/s_{pq})^2` for a uniform aperture; it falls as NSIDE to the
   power -2 and a fringe raises it, to at most 0.56 for :math:`p/s_{pq}`
   between 0.05 and 0.45. It matters for a site near a pole of the Earth, and
   for a Galactic-frame map at HERA's latitude, where the south Galactic pole
   transits 3.7 degrees from the zenith.

``horizon``
   :math:`p \le 3\epsilon` radians. The horizon cuts through pixels. When it
   runs along a pixel ring the error falls only as NSIDE to the power -1 and
   reaches :math:`p/3` for an almost isotropic beam (a quarter of :math:`p` for
   the short dipole). The advice does not evaluate beams, so it applies this to
   all, although a dish many wavelengths across barely responds there.

The constants come from package beams summed on rotated HEALPix grids against a
quadrature that ends exactly at the horizon (for beams of 1 to 14 wavelengths
it changed by less than 1e-12 of the autocorrelation on refinement). Applied to
1320 random cases that were not used to fix them (beam pairs of 0.05 to 25
wavelengths in four tapers and the short dipole, baselines of 0 to 90
wavelengths, the map pole at random, at or near boresight) at the coarsest grid
they allow, the largest error for a uniform sky was 0.83, 0.92, 0.95 and 0.73
of the targets 1e-1, 3e-2, 1e-2 and 1e-3. Structured skies, with their peak
brightness as the unit, reached at most 0.40. The ``rime`` HEALPix solver, run
for three site and map-frame pairs, five NSIDE values from 16 to 256, 16
baselines of 0 to 50 wavelengths and four beams, was off by at most 3.8e-3 at
the NSIDE advised for 1e-2, with the map pole at the zenith, and by 3.2e-4 for
an ICRS map at HERA's latitude.

Four things are outside that accuracy:

- It is a fraction of the autocorrelation. A smooth sky leaves a long baseline
  much less signal than that (below 1e-4 at 50 wavelengths for a uniform sky and a
  5 wavelength dish), so the error can exceed the visibility itself.
- Sky structure finer than the pixels. If a map holds an independent value in every
  pixel and the sky is taken as constant inside each, the beam and fringe vary
  within a pixel and the sum at pixel centres misses that: by 24 % of that
  sky's visibility at 2 pixels per :math:`t_{pq}`, 6.8 % at 3 and 1.5 % at 5
  (rms, NSIDE 32, a 5 wavelength dish). No NSIDE advice from beam and fringe removes it.
- BeamFITS products. Their scale describes the file's grid, and the three
  conditions were measured with analytic beams only. The warning for such a
  product says that its limit is an estimate.
- Squint, offset reflectors, blockage, surface errors and pointing offsets. The
  measurements used analytic beams without them.

The recommendation is the smallest power-of-two NSIDE, no larger than 65536, that
satisfies the limit. A run that sums a HEALPix map (``sky_representation:
healpix_map`` or ``hybrid``) takes the target from the required field
``visibility.pixel_sum_accuracy``, which has no default. To try another target
without editing the document, call the function with a set-up simulator:

.. code-block:: python

   from radiosim.utils.healpix import derive_beam_sampling_requirement

   advice = derive_beam_sampling_requirement(
       selected_baselines=simulator.baselines,
       beam_state=simulator.beam_state,
       observation_frequencies_hz=simulator.config.frequency.channel_frequencies_hz,
       actual_nside=128,
       accuracy=1e-3,
   )
   print(advice.recommended_nside, advice.limiting_condition)

Advice is logging-only: neither the requested NSIDE nor an already loaded payload
is resampled, mutated, or changed automatically. A coarse grid produces:

.. code-block:: text

   HEALPix nside={actual} has pixel scale {pixel_rad:.6g} rad, above the
   sampling limit {limit_rad:.6g} rad derived for
   visibility.pixel_sum_accuracy={accuracy:g} (a fraction of the autocorrelation),
   set by {the beam product times the fringe | a map pole inside the beam | the
   horizon cut} (beam product scale {product_rad:.6g} rad, fringe
   {fringe_rad:.6g} rad; baseline {p}-{q}, frequency {frequency_hz:.6g} Hz). Use at
   least nside={recommended}; the run's NSIDE is unchanged. The limit was measured
   with plain analytic beams and assumes a sky smooth on the pixel scale: a map
   with independent values in its pixels has a further error that no such limit
   covers.

When a BeamFITS beam sets the limit, the scale is named ``beam product scale from
the BeamFITS grid step`` and the last sentence starts:

.. code-block:: text

   The limit was measured with analytic beams only, so for this BeamFITS product it
   is an estimate and the accuracy is not established; it also assumes ...

Because the advice is logging-only, it never fails a run. A limit finer than
NSIDE 65536 can resolve clamps the recommendation to 65536 and sets
``BeamSamplingRequirement.recommended_nside_clamped``; the warning then says
the advice is clamped. This happens with finely sampled BeamFITS grids: the
smallest native-grid step sits on the first zenith-angle ring, at roughly
:math:`\sin(\Delta\theta)\,\Delta\phi`, so a 0.5° × 0.5° grid already asks for
a pixel finer than NSIDE 65536. Point-source runs compute and log no NSIDE advice.

The baseline, frequency, handler identities, metric kind, feature scales,
accuracy, limiting condition, pixel limit, and recommendation identify the exact
limiting canonical product.
Missing, ambiguous, non-finite, non-positive, or unmatched state raises
``BeamSamplingDerivationError`` rather than disabling advice.

Visibility-result provenance
----------------------------

Every successful point-source or HEALPix run publishes the exact immutable
loaded beam state:

.. code-block:: python

   result = simulator.run()
   beam_snapshot = result.beam_state.to_snapshot()

``to_snapshot()`` returns a fresh detached JSON-safe snapshot. It records mode,
canonical antenna assignments, analytic dimensions and
parameters, FITS resolved transport provenance and validated domains, handler
IDs, deduplication relationships, feature scales, and deterministic
fingerprints. It contains no ``UVBeam``, evaluator, data or backend array,
``BeamSystem``, lock, logger, renderer state, observability reference choice, or
``BeamSamplingRequirement``. Mutating a returned snapshot cannot change the
Simulator state or a later result.
