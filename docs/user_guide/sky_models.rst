Sky Models
==========

RadioSim supports multiple sky models for visibility simulations.

Gaussian source morphology
--------------------------

Point components may carry ``major_arcsec`` and ``minor_arcsec`` FWHMs and a
``pa_deg`` major-axis position angle measured east of catalogue north. A
``rime`` run with such a source must state how it is evaluated, since both
readings are in use:

.. code-block:: yaml

   visibility:
     gaussian_source_model: sphere_exact   # or flat_envelope

Setup refuses a Gaussian sky without it (``gaussian_source_model_required``); a
sky of points is not asked.

**Flat envelope** (``flat_envelope``). The direct RIME solver pushes the catalogue East/North angular tangents through
the pressure-zero ICRS-to-AltAz transform independently per source and time.
The full ENU baseline, including its vertical component, is projected onto
those tangents before the Gaussian Fourier envelope is evaluated. Applying
the catalogue ellipse covariance in this basis transports its position angle
and retains the transform's local angular scale, including aberration.

This is a local small-source approximation with the Jones response evaluated
at the component centre. It does not integrate sky curvature or Jones variation
across a large extended component. Independent public-path regressions compare
the envelope amplitude with converged resolved-brightness quadrature for narrow
circular and elliptical sources. Zero-size components follow the point-source
path, and zero baselines retain the component's integrated flux.

**Sphere-exact** (``sphere_exact``). The source is a flux density on the sphere,
written in the orthographic coordinates ``(l, m)`` of the centre's ICRS tangent
plane (``l`` East, ``m`` North):

.. math::

   \hat n(l, m) = \sqrt{1 - l^2 - m^2}\,\hat s_0 + l\,\hat E_0 + m\,\hat N_0,
   \qquad dS = S\,G(l, m)\,dl\,dm,

with ``G`` the unit-integral Gaussian of the catalogue widths and position angle.
Linear polarization is the centre's, carried along the great circle to each
point. This is the definition ``mmode`` uses. With a beam, a horizon and the
exact square root the integral has no closed form, so each source becomes the
nodes of a quadrature before the solve, and the solver treats each node as a
point source: its own apparent direction, fringe, ``w`` term, Jones chain,
smearing and horizon test.

* *Error.* Each principal axis uses the smaller of a Gauss-Hermite and a
  trapezoidal rule, sized so that the error on a fringe of the run's largest
  wavenumber ``k = 2 pi (max |b| + max D) / lambda_min`` is at most ``2**-60`` of
  the flux. For FWHM from 0.5 arcsec to 12 degrees and ``k`` from 1 to 2e5 the
  error measured on one axis, ``w`` term included, was at most 6.4e-15. The
  bound assumes the beam is smooth on the scale ``lambda / D``; a beam with
  kinks, such as a bilinearly interpolated BeamFITS grid, converges more slowly.
* *Cost.* The run is as expensive as one with a point source per node. A
  circular source at 160 MHz needs 36 nodes for 5 arcsec and 689 for 5 arcmin
  on baselines up to 1.2 km, and 100 and 5102 on baselines up to 8.9 km. The
  count grows with the square of (longest baseline x source size) once the
  source is resolved. The solver logs it.
* *Size.* The nodes of a source wider than about 14 degrees FWHM leave the
  hemisphere of its tangent plane, and the run is refused
  (``GaussianSourceExtentError``).
* *Horizon.* A source that straddles the horizon is cut node by node, not at its
  centre. The cut is a step, which no smooth quadrature resolves, so that sample
  is only as good as the node spacing: for 1 Jy sources of 1 arcmin and 30
  arcmin under a unit beam the error in ``V_XX`` (0.5 Jy when fully up) reached
  0.06 Jy on baselines up to 24 m and 0.008 Jy on 8.9 km. A source wholly above
  the horizon is not affected, at any distance from the phase centre.

The two models differ by the curvature phase ``-pi w |delta|^2`` and by the
variation of the Jones response across the source. Under a unit beam, for a 1 Jy
circular source at 60 degrees elevation, ``V_XX`` changes by up to 8.7e-8 (5
arcsec), 1.1e-5 (1 arcmin) and 3.9e-5 (5 arcmin) on baselines up to 1.2 km.

``mmode`` has the sphere-exact model only: it accepts an omitted field or
``sphere_exact`` and refuses ``flat_envelope`` (``gaussian_source_model_mmode``).
It also refuses a shape that is neither a point nor a Gaussian
(``mmode_point_morphology_malformed``) and a source that needs more than 64 nodes
on an axis, a limit ``rime`` does not have; see :doc:`configuration`.

Point-to-HEALPix materialization and HEALPix-targeted combination reject
components with either Gaussian width nonzero. They currently bin delta
sources and cannot render an extended brightness distribution. This rejection
also applies below the pixel scale and with
``visibility.allow_lossy_point_rasterization=true``: that opt-in permits
point-position quantization, not loss of Gaussian morphology. Exactly
zero-width components may still be binned as delta sources.

Keep extended sources in the point payload and use ``rime`` with
``visibility.sky_representation: point_sources`` or ``hybrid``. Default mixed
point/map preparation preserves the Gaussian point components separately from
the HEALPix maps.

Horizon and refraction
----------------------

``rime`` keeps a point source or a HEALPix pixel at a time sample when the
altitude of its position, for a pixel its centre, is above zero, and drops it
otherwise. A pixel therefore counts with its whole flux or not at all: it is not
divided where the horizon crosses it, and it enters or leaves in one step. The
summed area of the pixels kept therefore differs from 2 pi sr, in steps of
``1 / (6 NSIDE**2)`` of 2 pi. For ICRS maps at the HERA site (latitude -30.7215 deg,
longitude 21.428 deg, 1073 m), sampled every 10 s for 24 hours from
2025-01-01T00:00:00 UTC, the difference as a fraction of 2 pi was:

===== ======= =======
NSIDE Largest RMS
===== ======= =======
16    1.30e-3 1.85e-4
32    4.88e-4 1.14e-4
64    3.66e-4 7.60e-5
===== ======= =======

The largest values held for one or two samples (10 to 20 s), so what a coarser time
grid meets depends on its start time, and a finer one may find larger values.

Neither solver models atmospheric refraction. The altitude and azimuth are those
of the pressure-zero transform, so neither the horizon test, the beam nor the
parallactic angle uses the higher, refracted direction in which the source
appears. The size of the omitted shift, from
astropy's own refraction model at a wavelength of 2 m, 900 hPa and 15 deg C (dry
air, then 50 % relative humidity):

================== ========== ==============
Altitude (deg)     Dry        50 % humidity
================== ========== ==============
5                  476 arcsec 559 arcsec
15                 183 arcsec 212 arcsec
30                 86 arcsec  100 arcsec
60                 29 arcsec  34 arcsec
================== ========== ==============

HEALPix-to-point polarization bases
-----------------------------------

Raw HEALPix-to-point conversion interprets Q/U in the IAU North-through-East
tangent basis of the map's ``coordinate_frame``. For Galactic maps it rotates
the flux-density components into the local ICRS basis of each returned RA/Dec.
With ``p`` the ICRS position angle of Galactic North, the convention is
``(Q + i U)_ICRS = (Q + i U)_Galactic * exp(2 i p)``. I, V and the magnitude
of linear polarization are invariant. An omitted Q or U map supplies zero
before rotation; the other component can generate both ICRS outputs.

This is a tangent-basis change at the pixel centres, without map
interpolation. The conversion still requires ``lossy=True``, because the
sources sit at pixel centres and have values only at the map's channels, and
keeps the existing restrictions on
dropping attached native materialization evidence. HEALPix/COSMO input must
already have been normalized to RadioSim's IAU convention; this frame rotation
does not apply an additional U-sign flip.

Point-to-HEALPix polarization bases
-----------------------------------

Point-source Q/U are IAU North-through-East components in the ICRS tangent
basis of their RA/Dec. Raw conversion with ``coordinate_frame="galactic"``
rotates each source's evaluated Q/U into its local Galactic basis before
summing sources into pixels. Point contributions to unattached Galactic
HEALPix combination use the same convention. The rotation follows
sampled-channel selection or spectral scaling and Faraday rotation, and
precedes brightness conversion and storage casts. Reference Q/U can be zero
while sampled channels carry the polarization to rotate.

A map's Q/U are written in the North/East basis of each pixel's *centre*, and
the HEALPix solver reads them there. In ICRS and Galactic maps alike, every
source's Q/U is therefore also parallel-transported along the great circle
from the source to the centre of its pixel: ``(Q + i U)`` gains
``exp(2 i a)``, with ``a`` the position angle, in the centre's basis, of the
source's own North carried there. The angle is zero for a source at a pixel
centre, small near the equator, and large near a pole, where North turns
quickly with right ascension.

I and V are unchanged by this basis change. Linear-polarization amplitude is
preserved per source; sources sharing a pixel may cancel after their rotated
components are summed. The change adds no HEALPix/COSMO U-sign flip.
Position quantization remains lossy; use pixel-centred sources when checking
an exact frame-conversion round-trip.

``materialize_healpix_model()`` still targets ICRS maps. Public preparation
continues to reject linearly polarized ICRS points binned into Galactic maps
with attached native evidence; the frame rotation does not authorize dropping
or reissuing that evidence.

Bright-source subtraction and map frames
----------------------------------------

``subtract_bright_sources(sky, catalog=...)`` takes candidate positions from
a point catalogue, whose RA/Dec are ICRS. On an ICRS map they are projected
onto pixels directly; on a Galactic map each position is first transformed to
Galactic ``(l, b)`` with astropy, the same rotation point-to-HEALPix binning
uses, so a source is searched for in the pixel that contains its true
position. A map frame without such a transform raises ``ValueError`` rather
than reading RA/Dec as that frame's longitude and latitude. The fit, subtraction and inpainting work on the
map's own pixels, and auto-detection (``catalog=None``) uses no external
direction, so neither depends on the frame. One sky held in ICRS and in
Galactic coordinates is pixelised on two different grids; the two
subtractions agree to the accuracy of the Gaussian fit on each grid, not pixel
for pixel.

Bright-source subtraction: gate modes and report
------------------------------------------------

``subtract_bright_sources`` requires ``gate_mode``; there is no default,
because a source may cross the threshold inside the band and two readings are
legitimate:

``"reference"``
   One decision per source, from its flux at ``frequency_hz``, applied to every
   channel. A source that passes is removed everywhere, including channels
   where it is fainter than the threshold.

``"per_channel"``
   A separate decision in every channel, against that channel's own flux. The
   source stays in the channels where it is fainter.

Under both, a source that fails is neither subtracted nor inpainted. With a
``catalog`` the decision uses the catalogue's flux, evaluated from each source's
declared spectrum in the map's channels; otherwise the fitted Gaussian's
integrated flux. A catalogue without point sources is rejected, and so is a
``frequency_hz`` that is not a channel of the map within
``frequency_tolerance_hz`` (1 Hz by default).

.. code-block:: python

   cleaned = subtract_bright_sources(
       sky,
       flux_limit_jy=2.0,
       frequency_hz=150e6,
       gate_mode="per_channel",
       catalog=catalog,
       inpaint_method="minimum_curvature",
   )
   report = cleaned.provenance.source_subtraction_report
   print(report.summary())
   for source in report.unremoved:
       print(source.reason, source.lon_rad, source.lat_rad, source.removed_jy)

The report counts every candidate in every channel as removed, below the
threshold, or not removed. The status is ``ABOVE_THRESHOLD`` when no candidate is
listed as not removed and ``INCOMPLETE`` otherwise; ``INCOMPLETE`` never passes
the disjointness check. The reasons are:

* ``max_sources``: dropped by the cap, so still in the map;
* ``patch_too_small``, ``fit_failed``: could not be fitted;
* ``flux_left``: ``flux_limit_jy`` or more is still in the map. With a
  catalogue, the net flux removed (the subtracted Gaussian minus what inpainting
  put back) falls that far short of the catalogue flux; a wrong catalogue
  position shows up here. In automatic detection, the flux left is measured on
  the finished map (see below);
* ``over_subtracted``: ``flux_limit_jy`` or more above the catalogue flux, or in
  automatic detection above what was in the map over the local background, was
  removed;
* ``blended``: the same mismatch, where the pixels it was judged on (with a
  catalogue the fitting patch, in automatic detection the measuring disc) hold
  pixels another candidate was subtracted from;
* ``width_at_bound``: automatic detection only. The fitted width ended on its
  upper bound (FWHM 5 pixels) and ``flux_limit_jy`` or more is left. A candidate
  on the bound with less left is counted removed;
* ``unmeasured``: automatic detection only. The flux left could not be measured,
  because the measuring disc would reach beyond 60 degrees of the source or the
  known pixels around it do not span a plane (at NSIDE 4, five sigmas of a fit
  on the width bound are about 156 degrees).

Candidates whose fitting patches share a pixel, directly or through a chain of
others, are fitted together in one least-squares solve: each keeps its own
Gaussian and its own planar baseline, and a pixel's background is the baseline
of the candidate whose centre is nearest. Fitted one at a time, each fit held
part of its neighbour, and the overlap was subtracted by both or by neither.
On maps where candidates chain across a large area (automatic detection along
the Galactic plane) this solve is the slow part of the subtraction; see the
changelog for timings.

In automatic detection there is no reference flux, and the fit cannot vouch for
itself: its planar baseline absorbs part of a source the patch is too small for.
So the flux left is measured on the finished map: the map less a local
background, summed over the pixels within the fitted centre's offset plus
``flux_left_radius_sigma`` fitted major-axis sigmas of the candidate and over
its patch. ``flux_left_radius_sigma`` is required in automatic detection, with
no default, and rejected with a ``catalog``. A larger disc holds more of a
source whose wings the fit under-reads; a smaller one draws its background from
nearer, where the map differs less from it. The background is
the thin-plate spline through the known pixels within 3 neighbour steps of that
disc (the surface of ``"minimum_curvature"``), so a background that is uniform
or a uniform slope on the disc's tangent plane is removed to rounding; structure
in the map around the disc moves the measurement, either way. On the 408 MHz
Haslam map, with no source at all, the measurement read a median of 3 to 8 Jy
at NSIDE 128 above 30 degrees of Galactic latitude (radius 5, fits of FWHM 1.5
to 3 pixels) and hundreds to thousands of Jy near the Galactic plane at NSIDE 32
and 64 (see the changelog); on such a map most detected sources are listed as
not removed, which is what the report can show. A source next to
another one, subtracted or not, has the other's residual or flux in its disc or
in the pixels the background is drawn from.

Two cases still leave a whole source in an ``ABOVE_THRESHOLD`` map: the
detection gate reads the fit, whose width is capped, so a source wider than the
cap can be counted below the threshold (in the changelog's samples from FWHM 6
pixels for 15 Jy, 8 for 30 Jy and 10 to 12 for 100 Jy at NSIDE 16 and 32), and a
source whose peak pixel is below ``detection_peak_fraction`` of the threshold is
never a candidate (at NSIDE 64, 15 Jy from FWHM 3.5 pixels, 50 Jy from 6.5 and
100 Jy from 9).

When this matters, give a ``catalog``: then the decision and the shortfall are
measured against the catalogue's flux, and a source left behind is reported as
``flux_left``.

Inpainting
^^^^^^^^^^

With ``inpaint_mask_sigma > 0`` (the default 3) the pixels within that many
fitted sigmas of each subtracted source are filled, and ``inpaint_method`` is
required: there is no default. ``inpaint_mask_sigma=0`` leaves the subtracted
pixels as they are and takes no ``inpaint_*`` argument. Each channel is filled
with its own mask, and what was chosen is recorded in
``source_subtraction_report.inpaint``.

``"minimum_curvature"``
   A thin-plate spline through the known pixels within 3 neighbour steps of
   each hole, on the plane tangent at the hole's centre: the minimum-curvature
   surface of Remazeilles, Dickinson & Banday (2015). A uniform slope across
   the hole comes back to rounding.

``"harmonic"``
   Each hole starts at the mean of the known pixels bordering it; the channel is
   band-limited at ``inpaint_lmax`` (required) again and again, replacing only
   the hole pixels, until the remaining change is below ``inpaint_rtol``
   (default 1e-6) of the local scale. If that takes more than
   ``inpaint_max_iterations`` (default 1000) it raises. The remaining change is
   estimated from the last two steps, so it can stop early when the steps do
   not shrink geometrically. A hole much wider than the band limit resolves
   converges slowly or not at all, and so does a map where the transform's own
   error at that band limit exceeds the target (an exactly constant map at a
   high ``inpaint_lmax``): lower ``inpaint_lmax``. It needs every pixel outside
   the holes finite.

``"fitted_background"``
   The planar background of each source's own Gaussian fit, evaluated on the
   hole.

Under every method a hole with no known pixel around it, or a fill that takes
a channel that was positive at every finite pixel to zero or below, raises
``InpaintError``. NaN pixels (the outside of a partial-sky map densified with
NaN) are not judged; a channel with a finite pixel at or below zero is not
checked, and a channel with no finite pixel has no known pixel to fill from.

On a real map the methods differ. The changelog's real-map sample adds eight
100 Jy sources (FWHM 2 pixels) to the Remazeilles et al. Haslam 408 MHz map at
NSIDE 128, four next to bright Galactic structure and four in quiet fields, and
subtracts them with a catalogue. In the quiet fields the filled pixels were
0.20 to 0.28 K rms from the truth with ``minimum_curvature``, 0.15 to 0.54 K with
``fitted_background``, and 0.90 to 1.65 K and 1.09 to 2.96 K with ``harmonic``
at ``lmax`` 64 and 128; the net flux left within 6 pixels was -0.18 to +0.91 Jy,
-0.72 to +1.51 Jy, -10.7 to +8.3 Jy and -1.8 to +18.1 Jy. Next to Galactic
structure the Gaussian fit itself is off by -76 to +15 Jy before any fill, and
every method is tens of kelvin wrong there. These are eight positions on one
map at one flux and width; they do not rank the methods in general.

A catalogue whose flux for a source differs from the map's by the threshold or
more is listed as well, because the report cannot tell that from a source left
behind. The report covers candidates only: a source absent from the catalogue,
or whose peak pixel is below ``detection_peak_fraction`` of the threshold, is not
in it. If you have established the status by other means, declare it with
``sky.provenance.replace(source_subtraction=..., source_subtraction_report=None)``.

``prepare_sky_model`` cuts a point catalogue to match a ``per_channel`` map. A
source enters a channel only where its own flux is at or above the threshold
there, as a ``PointSpectrum`` sampled on the map's channels; sources below it in
every channel are dropped. The cut applies under every ``mixed_model_policy``
and is recorded in the catalogue's ``provenance.notes``. Because of the cut a
catalogue that reaches below the threshold counts nothing twice, but it must be
complete from the threshold up in every channel: the disjointness check refuses
a catalogue whose ``flux_completeness_jy`` starts above the lowest of the
per-channel thresholds scaled to its frequency (sources between the two are
removed from the map in some channel and may be missing from the catalogue), or
ends below the highest.

Declared provenance states the mode too: ``source_subtraction_gate_mode`` is
required in ``SkyProvenance`` and in a source's ``provenance_override`` when
``source_subtraction`` is ``above_threshold`` or ``incomplete``.

Source positions are stored in ``float64`` under every precision preset (they
are part of the phase path). The subtraction uses the positions as stored.

Sky Regions
-----------

A ``region`` restricts a loader, a recipe or ``SkyModel.filter_region`` to
part of the sky. There are three shapes, each chosen by name, and a union of
them; no shape is a default. What holds at a boundary is stated with each
shape below.

``sky_circle``
   Every point within ``radius_deg`` of a centre by great-circle separation
   (``separation <= radius``, computed in float64). A point exactly on the
   boundary is decided by that computed separation, whose rounding can put it
   on either side. The radius is in (0, 180]; 180 deg is the whole sky.

``coordinate_range``
   Explicit bounds ``ra_min_deg``, ``ra_max_deg``, ``dec_min_deg``,
   ``dec_max_deg``. Right ascension runs eastward from the minimum to the
   maximum; a minimum greater than the maximum wraps through 0 (``350`` to
   ``10`` is 20 deg wide), and ``0`` to ``360`` is every right ascension.
   Declinations lie in [-90, 90]; a bound may be a pole exactly, and the
   range then holds that pole whatever its right ascension. A range cannot
   extend across a pole: such a region is a ``sky_rectangle``. A source's
   coordinates are compared in radians with ``np.radians`` of each bound, so a
   source placed with ``np.radians(bound)`` lies on the bound and is inside.
   ``360`` to ``0`` (one right ascension) is refused.

``sky_rectangle``
   A rectangle on the gnomonic plane tangent at a centre: it spans
   ``tan(width_deg / 2)`` on each side along the east-west axis and
   ``tan(height_deg / 2)`` along the north-south axis, so ``width_deg`` and
   ``height_deg`` are its full angular width and height measured through the
   centre. Its edges are great-circle arcs, it may hold a pole, and each side
   is below 180 deg (a gnomonic plane covers less than a hemisphere). At a
   centre on a pole the axes follow the centre's right ascension. A point is
   inside when each of four edge dot products, computed in float64, is not
   negative; a point exactly on an edge is decided by that computed value and
   can fall on either side.

.. code-block:: yaml

   sky_model:
     region:
       shape: coordinate_range
       ra_min_deg: 350.0
       ra_max_deg: 10.0
       dec_min_deg: -35.0
       dec_max_deg: -25.0
     sources:
       - kind: nvss
         region:                      # a source's own region replaces the global one
           - shape: sky_circle        # a list is a union
             center_ra_deg: 83.6
             center_dec_deg: 22.0
             radius_deg: 5.0
           - shape: sky_rectangle
             center_ra_deg: 180.0
             center_dec_deg: 89.0
             width_deg: 10.0
             height_deg: 6.0
         options:
           vizier_host: vizier.cfa.harvard.edu
           flux_limit: 0.01
           flux_quantity: integrated
           position_frame: icrs
           source_sizes: none
           linear_polarization: none
           spectral_index: fixed
           fixed_spectral_index: -0.7

.. code-block:: python

   from radiosim.core.sky.operations.region import SkyRegion

   circle = SkyRegion.sky_circle(ra_deg=83.6, dec_deg=22.0, radius_deg=5.0)
   band = SkyRegion.coordinate_range(350.0, 10.0, -35.0, -25.0)
   patch = SkyRegion.sky_rectangle(ra_deg=180.0, dec_deg=89.0, width_deg=10.0, height_deg=6.0)
   region = SkyRegion.union([circle, band, patch])

The retired ``box`` (``width_deg``, ``height_deg``), whose width read either
as a span of right ascension or as an angle on the sky, is refused with the
names of both replacements, and ``cone`` is refused with the name
``sky_circle``; a region without a ``shape`` is refused too.

What was checked: ``sky_rectangle`` membership agreed with wcslib's gnomonic
(``TAN``) projection through ``astropy.wcs`` at every one of 200,000 points in
each of seven rectangles (at mid declination, across RA 0, holding a pole,
centred on each pole, 170 x 100 deg, and 0.2 x 0.1 deg), its area with
Gauss-Bonnet on wcslib's corners to 1e-9 relative and with a quadrature of the
gnomonic area element to 1e-12, and its HEALPix mask with the centre-inside
pixels of that oracle; a ``coordinate_range`` agreed with plain bound
comparisons at every one of 200,000 points in each of five ranges (across RA
0, ending at 360, a polar cap, touching the south pole), and a source placed
with ``np.radians`` of an integer bound was inside for every integer value of
each of the four bounds. ``region.area_sr()``
is exact for every shape and for unions: five unions holding rectangles agreed
with a 30-digit quadrature to better than 5e-13 relative.

Available Sky Models
--------------------

Every registered loader, as the loader registry declares it (the tables are
generated by ``tools/generate_reference.py``). A source's ``kind`` is a loader
name or one of its aliases:

.. include:: ../generated/loaders.rst.inc

An alias resolves to its loader with the options it binds:

.. include:: ../generated/loader_aliases.rst.inc

GLEAM Catalog
^^^^^^^^^^^^^

The GaLactic and Extragalactic All-sky MWA (GLEAM) catalog provides
point source positions and fluxes.

.. code-block:: python

   from radiosim.core.precision import PrecisionConfig
   from radiosim.core.sky.loaders import load_gleam

   precision = PrecisionConfig.double()
   sky = load_gleam(
       flux_limit=1.0, max_rows=10000, precision=precision,
       vizier_host="vizier.cfa.harvard.edu",
       flux_quantity="peak", spectral_index="catalogue",
       position_frame="icrs",
       missing_spectral_index=-0.8,
   )

Configuration:

.. code-block:: yaml

   sky_model:
     flux_unit: "Jy"
     sources:
       - kind: gleam
         flux_limit: 1.0
         max_rows: 10000
         catalog: gleam_egc
         vizier_host: vizier.cfa.harvard.edu
         flux_quantity: peak
         position_frame: icrs
         spectral_index: catalogue
         missing_spectral_index: -0.8

Catalogue Load Conventions
^^^^^^^^^^^^^^^^^^^^^^^^^^

A catalogue load states every convention that changes what it loads. None
has a default: a load that leaves one out is refused before any request,
with a message naming the choices, and each value used is written to the
model's ``provenance.notes`` with a report of the rows it decided.

* ``flux_limit``: the cut in Jy on the stated flux column.
* ``flux_quantity``: ``integrated`` or ``peak``; a catalogue that publishes
  only one refuses the other. GLEAM ``integrated`` takes ``Fintfit200``
  (``Fintfit200-SP`` for GLEAM-X), or ``Fintwide`` where the fit is blank,
  and reports how many rows did.
* ``position_frame``: ``fk5`` or ``icrs``, on every VizieR catalogue but 3C
  (whose B1950 positions are read as FK4). VizieR declares the
  ``RAJ2000``/``DEJ2000`` columns of all 14 J2000 tables FK5
  (``<COOSYS system="eq_FK5">``, in the answers recorded on 2026-12-01); the
  survey papers, in the parts read for this choice, say "J2000" or name no
  frame. ``fk5`` rotates the positions, and any position angle
  with them, to ICRS: by 25 mas on average over the sky and 32 mas at most.
  ``icrs`` takes them as they stand. A shift of 32 mas turns a source's phase
  by 1e-3 rad at 1000 wavelengths. RACS positions come from CASDA, not
  VizieR, and take no such option.
* ``row_selection``: on every catalogue with more than one selection (VLASS,
  WENSS, MALS); the load reports the rows and flux the selection removed.
* ``source_sizes``: ``intrinsic`` (beam-deconvolved Gaussian sizes) or
  ``none`` (points), on TGSS, SUMSS, NVSS, VLASS and LoTSS. LoTSS loads its
  own deconvolved axes (``DCMaj``, ``DCMin``, ``DCPA``) as published, and the
  catalogue gives one to many sources its paper would not call resolved: of
  394 DR2 rows in a cone at (180, +50) deg (CfA, 2026-11-18), 323 have a
  nonzero ``DCMaj``, and 21 lie above the envelope of Shimwell et al. 2022,
  Eq. 2. Under ``intrinsic``,
  NVSS states ``size_upper_limits`` (``zero``, ``half`` or ``limit``: how an
  axis flagged ``<`` loads: as 0, half the limit, or the limit; a row whose
  axes are both limits, which NVSS lists without a position angle, is a point
  under ``zero`` and under ``half`` or ``limit`` a circle whose diameter is
  half, or all, of its minor-axis limit). ``half`` and ``limit`` also need
  ``limit_sizes_with_angle``, for a row with two limits that does have a
  position angle: ``point`` (two limits measure no size) or ``ellipse`` (the
  scaled limits at that angle). TGSS states ``resolved_test``
  (``size_errors`` with ``resolved_error_multiple``, or ``flux_ratio``,
  Intema et al. 2017 Eq. 3), loading the deconvolved axes of resolved rows
  and points for the rest. TGSS sizes are deconvolved only north of the GMRT
  latitude (+19.1 deg), where the beam is a 25 arcsec circle. South of it the
  mosaic beam depends on the mosaic centre's declination: the table names
  each row's mosaic (``Mosaic``) but not where its centre lies. That beam is
  never smaller than the circle, so a southern row judged unresolved against
  the circle loads as a point, and a load is refused only when a southern row
  would be deconvolved. A Gaussian row with unequal axes
  and a blank position angle is refused.
* ``linear_polarization``: ``catalogue`` or ``none``, on NVSS. ``catalogue``
  loads Stokes Q and U from the published integrated polarized flux density
  ``polFlux`` and the electric vector's position angle ``polPA``, which is half
  the arctangent of U over Q in the survey's images (Battye et al. 2009); those
  are taken to follow the IAU sense, from north through east, which the NVSS
  documentation read does not state. The flux density's noise bias is already subtracted, so a row without a
  detection has a zero or negative value and no angle (79 of 179 rows in a
  cone at (150, +2) deg; CfA, 2026-11-18), and loads unpolarized. The
  catalogue gives no rotation measure: the angle is the one measured at 1.4
  GHz and stays the same at every simulated frequency, and Q and U scale with
  the row's Stokes I. At low frequencies, where Faraday rotation and
  depolarization change both, that is a strong assumption. ``none`` loads
  every row unpolarized. Stokes V is 0 either way.
* ``spectral_index``: ``catalogue`` (the published index, with
  ``missing_spectral_index`` for a row without one), ``fixed`` (every row at
  ``fixed_spectral_index``) or ``screened`` (MALS DR2: ``SpIndex`` only where
  every stated criterion holds, ``max_spectral_index_error``,
  ``min_signal_to_noise`` on ``FluxP / Islrms`` and
  ``max_pointing_distance_arcmin``; else ``SpIndexfit`` where its fit did not
  fail and, when ``max_spectral_index_error`` is stated, its error
  ``e_SpIndexfit`` is within it too; else the missing index). Wagenveld et al. 2024 suggest S/N 50 and
  about a degree. Given the simulated frequencies, the report gives the total
  at the lowest of them and its spread from the index errors.
* RACS states its ``table`` (``sources`` or ``components``); MALS DR1 states
  ``flagged_pointings`` (``include`` or ``exclude`` the 14 pointings Deka et
  al. 2024 flag in their Table 5) and may state ``max_pointing_noise_ujy``.
  A MALS repeat group skips a detection whose pointing is more than
  ``winner_noise_ratio`` times noisier than the group's quietest (DR1 3; DR2
  none unless written).

The row selections each catalogue offers, from its registry entry:

.. include:: ../generated/vizier_row_selections.rst.inc

VizieR Flux Limits
^^^^^^^^^^^^^^^^^^

Every VizieR point catalogue (``gleam``, ``vlass``, ``wenss``, ``nvss``,
``mals`` and the others in ``VIZIER_POINT_CATALOGS``) applies ``flux_limit``
the same way: **a row loads exactly when its loaded flux in Jy is at or above
the limit.** The loaded flux is the double nearest the catalogue's printed
value in Jy, the number the model's ``point.flux`` holds, so a row printed at
the limit typed loads (4.1 mJy loads as 0.0041 Jy and passes a limit of 0.0041)
and the check can be made on the loaded model. A limit of 0 keeps every row with a non-negative flux, and a
positive limit below the catalogue's resolution every row with a positive one
(a VLASS empty island of zero flux does not load); a negative limit, possible
from Python, also keeps the catalogue's negative fluxes down to it; a NaN or
infinite limit raises ``ValueError``.

The server is sent a cut that never excludes a row this rule keeps, written
as a plain number VizieR accepts on the column. On an integer column (WENSS
``Sint``, ``int32`` mJy) it is the least integer whose loaded flux reaches the
limit (VizieR rejects ``Sint>=42.5`` as an "Unrecognisable token"), so 43 mJy
and 42.5 mJy both send ``Sint>=43``. On a float column it is the limit in the
column's unit lowered by one part in 2**21 and rounded down to 9 decimals
(1 mJy on NVSS sends ``S1.4>=0.999999523``), so VizieR can return a few rows
just below the limit, which the loader drops. Two server behaviours make the
margin necessary or harmless: a column VizieR prints with ``precision="E18"``
(MALS DR2 ``FluxTot``) is compared at a value a few ulps from the printed one
in either direction, so a cut equal to a row's printed flux can exclude it;
and on a column printed to a fixed number of decimals VizieR rounds the cut to
those decimals, so ``S1.4>=4.25`` returns the 4.2 mJy rows. A cut halfway
between two printed values went to the even one in 134 of 140 cuts tried (14 on
each of ten flux columns, the same on CfA and IDIA, 2026-12-01); the other six,
all on GLEAM ``Fpwide``, went to the lower one. Either way rows from below the
limit can come back, never the reverse. A cut above 10**15 in the column's unit is sent as that bound, and one below
its negative is not sent.

Every number is loaded as printed. VizieR declares how many decimals each
column is printed with, and a value is read back through them: a column served
in single precision (LoTSS DR1 ``Sint``, VLSSr ``Sp``, 3C ``S178MHz``, the sizes
of TGSS, SUMSS and NVSS, MALS DR1 ``SpMALS`` and ``Freq``) loads as the double
nearest the printed number, and a mJy or MHz value as the double nearest its
printed number in Jy or Hz. A value that is not one its declared decimals can
print raises. MALS DR2 ``FluxTot`` is printed with 19 digits, more than a double
holds: it loads as the correctly rounded thousandth of the parsed double, which
in 3,000 rows (2 deg cone at (298.8, -19.4) deg, CfA, 2026-12-01) was the double
nearest the printed thousandth every time.

``max_rows`` is a limit per query: a union makes one query per member.
A load that reached it warns and says so in ``provenance.notes`` ("VizieR
stopped the query at max_rows=..."), because it is not a complete sample down
to the flux limit, and because VizieR does not fix which rows it sends: six
identical requests for 5 rows with no region returned six different sets of
rows for 9 of the 15 catalogues on CfA and 10 on IDIA, and LoTSS DR1 did so in
a 2 deg cone too (2026-12-01; which catalogues do so varies between runs). An
answer that VizieR cuts off without ``max_rows`` raises. Even a complete
answer can come back in another row order. The rows a limited answer holds
are neither the brightest nor the nearest the centre: three identical NVSS
requests for 5 rows on CfA on 2026-12-02 returned records (``recno``) 1 to 5
with no region and, in a 1 deg cone at (150, +2) deg, the 5 lowest record
numbers of its 179 rows, which hold 2.6 to 9.2 mJy (the cone's brightest row
holds 488.2 mJy) and lie 0.94 to 0.98 deg from the centre.
A ``max_rows`` of 0 (which astroquery would read as no limit), a negative
number or ``True`` raises before any request, also inside
``realistic_foreground``. ``load_racs`` warns and notes a CASDA query that
returns ``max_rows`` rows in the same way; there the limit is per table.

**Which rows a region loads.** A load with a ``region`` asks the server for an
area that contains the region, and RadioSim's own trim (the region's
``contains``) alone decides which rows are inside. A VizieR load sends each
part of the region as one cone: a sky circle with its radius plus one
arcminute, a coordinate range with the largest great-circle distance from its
middle to a point of the range plus one arcminute, a sky rectangle with the
distance from its centre to a corner plus one arcminute. VizieR's own box query
is not used, because its shape is not RadioSim's: through it, an NVSS box (now
a coordinate range) of 20 x 4 deg
centred at (150, +30) deg loaded 2,918 of the 3,017 rows at or above 3 mJy
that the box holds, and the boxes 20 x 2 deg at (45, +70), 16 x 2 deg at
(0, +50), 40 x 2 deg at (0, +84) and 20 x 2 deg at (200, -20) lost 29 of 563,
30 of 793, 12 of 335 and 73 of 1,504; the rows lost lay near the edge farther
from the equator, and every one of those boxes loads in full through the
enclosing cone (CfA, 2026-12-02 and -03; the full count of each box is that of
a cone half a degree larger trimmed to the box). No cone load lost a row in
the same measurement. A RACS load sends each part as declination and
right-ascension ranges on the columns RadioSim trims on (a rectangle as those
of its circumscribing circle, a range touching a pole with every right
ascension), a region crossing right ascension 0 as two ranges, and no ADQL
``BOX`` or ``CIRCLE``. The server's area is larger than the region, by up to
about the factor between a coordinate range and its enclosing cone (1.57 for
a small square, more for a long thin range, up to the whole catalogue for a
range spanning every right ascension), so a load
downloads more rows than it keeps, and ``max_rows`` counts rows of that area
outside the region.

**Which VizieR server answers: the** ``vizier_host`` **setting.** Every
VizieR load names the server it asks, and there is no default. In Python it is
the ``vizier_host`` keyword of every VizieR loader (``load_gleam``,
``load_mals``, ``load_nvss`` and the others), of ``get_catalog_columns`` and
of ``get_catalog_info(..., live=True)``; in a configuration it is
``vizier_host`` on a ``gleam``, ``mals`` or ``lotss`` source,
``options.vizier_host`` on the other VizieR kinds (``nvss``, ``vlass``,
``mals_dr2``, ...), and ``bright_catalog_kwargs.vizier_host`` for a
``realistic_foreground`` whose bright catalogue is a VizieR one (``gleam``, its
default, is); on the command line it is ``radiosim simulate --sky-model gleam
--vizier-host HOST`` and ``radiosim status --vizier-host HOST``. A missing host
is refused by name when the configuration is read or the loader is called,
before any request. The value is a host name such as
``vizier.cfa.harvard.edu``, with no ``https://`` and no path.

Every request of the load goes to ``https://<vizier_host>/viz-bin/...``, the
availability check before it probes that host, error messages name it, and
the model's ``provenance.notes`` record it, for example ``vizier/nvss
(host=vizier.cfa.harvard.edu)``. astroquery's own configuration
(``conf.server``, ``astroquery.cfg``) is not read for the host, and a host
outside astroquery's list of mirrors works too: IDIA's ``vizier.idia.ac.za``,
which astroquery 0.4.10 does not list, is asked like any other. One limit
remains: an ``astroquery.cfg`` whose ``[vizier] server`` names a host outside
that list makes ``astroquery.vizier`` fail to import (``TypeError``), and with
it RadioSim's catalogue loaders and its configuration reader, before any
setting is read (measured with ``vizier.idia.ac.za`` in the file); remove that
entry, which the ``vizier_host`` setting does not need.

For a given host the requests and the loaded rows are those the loader sent
and loaded before the setting existed, when the host came from astroquery's
configuration (the 15 recorded answers, each loaded three ways, compared
request for request against CfA named in ``astroquery.cfg``); only
``provenance.notes`` gained the host. Which hosts answer changes during a day.
On 2026-12-02 at 08:10 UTC a one-row NVSS request got HTTP 404 and an HTML page
from CDS, the row from CfA and from IDIA, and no answer from the other five
hosts astroquery lists; at 18:44 UTC CDS still answered 404, CfA answered with
a database error ("Couldn't connect with server") and IDIA did not answer
within 30 s; at 19:07 UTC a 50 mJy ``nvss`` load with
``vizier_host="vizier.cfa.harvard.edu"`` in a 1 deg cone at (150, +2) deg
loaded 10 rows, every request going to CfA while ``astroquery.cfg`` named
CDS, and the same load with ``vizier.idia.ac.za`` timed out after 60 s. A
load names the host it asked in its error, so another one can be tried.

An answer with no ``TABLE`` element and no error loads as an empty model,
because that is how VizieR answers a request of the loader's form that selects
no row: ``nvss``, ``vlass``, ``wenss`` and ``gleam_egc`` with a 1000 Jy cut
in cones of 0.5 and 1 deg at (150, +2) deg, on CfA on 2026-12-02, came back
with no ``TABLE`` and no error in 8 of 8 loads (HTTP 200, the first answer and
the loader's raw repeat alike). A failed request that looks the same cannot be
told apart from it.

VLASS Catalog
^^^^^^^^^^^^^

``vlass`` loads the VLASS Quick Look epoch 1 component catalogue at 3 GHz
(Gordon et al. 2021, ApJS 255, 30; VizieR ``J/ApJS/255/30``, table ``comp``).
The table lists every PyBDSF component from every Quick Look image, so it
contains flagged rows that should not all reach a simulation. Which rows load
is set in the catalogue's registry entry (``VIZIER_POINT_CATALOGS["vlass"]``),
not in the fetch code.

**Duplicates are always dropped.** Neighbouring Quick Look images overlap, so a
component there appears twice. ``DupFlag`` is 0 for a component that is not
duplicated, 1 for the preferred entry of a duplicated component, and 2 for the
entry that is "not the preferred version of this component"; the authors use
only ``DupFlag < 2`` (Gordon et al. 2021, Sect. 2.2; VizieR note 9). A
``DupFlag = 2`` row is never loaded, under any selection, because it would sum
the same emission twice. The preferred entry is the one with the higher peak
signal-to-noise, and its total flux can differ from the other copy's, so the
flux limit decides on the preferred entry's flux. In a few cases the preferred
entry is an empty island (``SCode = E``) with zero total flux; the source then
carries no flux in any selection, as in the authors' own samples. The same
happens when the preferred entry fails the selection's quality cut and the
other copy would pass it: the copy is never loaded, so the source is lost. In
the five cones of 1 deg at (150, +2), (200, +30), (40, -20), (300, +60) and
(10, +10) deg with the 2.5 mJy limit and ``main_sample`` (CfA, 2026-12-02),
15 sources were lost although their copy would pass, 0.46% to 1.96% of the
cone's loaded flux (the copies' ``Ftot`` over that of the loaded rows): 7
under an empty-island preferred entry, 5 under a preferred entry below the
flux limit, and 3 under one flagged ``QualFlag = 1`` (copies of 2.839, 9.216
and 12.143 mJy). Whether to load the copy instead is not yet decided.

**Quality selection** is the ``row_selection`` option:

``main_sample``
   The authors' main sample, ``MainSample = 1``: ``DupFlag < 2``,
   ``QualFlag`` 0 or 4, and not an empty island. VizieR note 11 calls it
   "suitable for most users", and it is the primary sample of Gordon et al.
   2021 (Sect. 3.4), about 1.9 million components.
``most_reliable``
   Only ``QualFlag = 0``: the authors' recommendation "to select only the most
   reliable measurements" (Sect. 2.3). It also drops components whose peak
   brightness exceeds their total flux (``QualFlag`` 4), which by the authors'
   inspection are 92% real, so it is less complete.
``main_with_sidelobes``
   The main sample's rules with the possible sidelobes kept: ``DupFlag < 2``,
   no ``QualFlag`` bit 2 (``QualFlag`` 0, 1, 4 or 5) and not an empty island.
   ``QualFlag`` is a bit sum, so 5 is a possible sidelobe whose peak exceeds
   its total flux. In a 1 deg cone at (150, +2) at 2.5 mJy it loads 97 of the
   103 rows ``all`` keeps (``main_sample`` 92); CfA, 2026-12-03.
``all``
   Every component, flagged or not, and empty islands. Duplicates are still
   dropped. Empty islands have zero total flux (``Ftot`` is 0.000 on all
   453 in the five 1 deg cones above, 418 of them not duplicates), so
   ``all`` loads them only with a flux limit of 0 or below, and they then add
   rows but no flux. ``main_sample`` excludes them by definition, and
   ``most_reliable`` kept none of them in those cones.

``QualFlag`` adds 1 when the peak-to-ring ratio is below 2 for a component more
than 20 arcsec from any other (a possible sidelobe), 2 when the peak is below 5
times the local rms, and 4 when the peak exceeds the total flux (VizieR note
10). The peak-to-ring test can flag the lobes of a bright extended source: in
a 1 deg cone at (RA, Dec) = (10, +10) deg two components of 1131 and 954 mJy
carry ``QualFlag = 1``, so ``main_sample`` and ``most_reliable`` both leave
them out. Use ``main_with_sidelobes`` (or ``all``) when bright extended
emission matters more than excluding sidelobes. On CfA (3 deg cone at (150,
+2), 2,423 rows, 2026-12-03) bit 4 equals ``Fpeak > Ftot`` on every row and bit
2 equals ``Fpeak < 5 Islrms`` on all but 2. Bit 1 is set exactly on the 273
rows with ``PeakToRing < 2`` and ``NNdist > 20``; 342 rows with ``PeakToRing
< 2`` have no ``NNdist`` and do not carry it.

.. code-block:: python

   from radiosim.core.precision import PrecisionConfig
   from radiosim.core.sky.loaders import load_vlass
   from radiosim.core.sky.operations.region import SkyRegion

   precision = PrecisionConfig.double()
   region = SkyRegion.sky_circle(150.0, 2.0, 1.0)
   stated = dict(
       flux_limit=0.0025, flux_quantity="integrated", source_sizes="intrinsic",
       position_frame="icrs",
       spectral_index="fixed", fixed_spectral_index=-0.7,
       vizier_host="vizier.cfa.harvard.edu",
   )
   sky = load_vlass(
       region=region, row_selection="main_sample", precision=precision, **stated
   )
   every = load_vlass(
       region=region, row_selection="all", precision=precision, **stated
   )

.. code-block:: yaml

   sky_model:
     sources:
       - kind: vlass
         options:
           flux_limit: 0.0025
           max_rows: 10000
           row_selection: most_reliable
           vizier_host: vizier.cfa.harvard.edu
           flux_quantity: integrated
           position_frame: icrs
           source_sizes: intrinsic
           spectral_index: fixed
           fixed_spectral_index: -0.7

The flag rules are sent to VizieR with the flux cut, so ``max_rows`` limits
rows that pass them: ``max_rows: 10000`` loads up to 10000 selected
components, not 10000 rows of which some are then discarded (it can count a
few rows just below the flux limit, which the server's cut may return; see
`VizieR Flux Limits`_). The loader also checks the rows it receives and drops
(with a warning) any that fail a rule.
The selection used is recorded in the model's ``provenance.notes``, for
example ``vizier/vlass (row_selection=main_sample)``.

A region or flux limit that selects no row (for VLASS, also a region whose
components all fail the row selection) gives an empty model and a warning
naming the catalogue, region, flux limit and selection, not an error; a sky
made only of such models simulates to zero visibilities. A failed VizieR
request still raises, and so does an answer whose rows at or above the flux
limit all fail the row rules sent with it (the server did not apply them, or a
column's values or type changed): such an answer cannot show that the
selection is empty. Rows below the flux limit are dropped whatever they hold
and are not judged by the rules. Rows that
fail a rule among rows that pass are dropped with a warning. An answer that is
not a catalogue answer (an HTTP error, an outage page, an error VOTable), or
that reports an error beside its rows, raises naming the server, the table and
the region part; no answer is cached, so a retry asks the server again. Every
VizieR loader asks for, and reads, only the one table its registry entry names
(``VIZIER_POINT_CATALOGS[key].vizier_table``, e.g. ``J/ApJS/255/30/comp``),
never another table of the same catalogue. A ``max_rows`` load without a
``region`` returns the first rows VizieR chooses to serve, which can change
between requests (`VizieR Flux Limits`_), so use a region without ``max_rows``
for a reproducible set of sources.

WENSS Catalog
^^^^^^^^^^^^^

``wenss`` loads the Westerbork Northern Sky Survey (Rengelink et al. 1997,
A&AS 124, 259; VizieR ``VIII/62``, table ``wenss``), 229,420 rows north of
dec +28.6 deg. The table joins two separately observed catalogues, which the
``Frame`` column tells apart (every value starts with one of these prefixes):

main part (``WNH...``)
   211,234 rows, dec +28.6 to +75.8 deg, at 325 MHz.
polar part (``WNP...``)
   18,186 rows, dec +74.5 to +89.8 deg, at 352 MHz.

"The frequency is 325MHz in the main part, and 352MHz in the polar part"
(VizieR ReadMe); the polar cap was observed in 8 bands of 5 MHz whose centres
average 352.0 MHz (De Breuck et al. 2002, Sect. 2.2). Each loaded row's
``ref_freq`` is its own part's frequency, read from its ``Frame``. The
model's ``reference_frequency`` is 325 MHz. The flux limit applies to each
row's ``Sint`` as catalogued, so at 325 MHz for main rows and 352 MHz for
polar rows; ``provenance.flux_completeness_freq_hz`` is the highest frequency
of the parts the loaded rows come from (352 MHz if any polar row loads, or if
none loads), where the band holds for any falling or flat spectrum.

**Multicomponent sources.** ``flg1`` is the source type: ``S`` a single
component, ``M`` a source of 2-4 components, ``C`` a component of an ``M``
source, ``E`` an extended source of more than four local maxima (Rengelink
et al. 1997, Sect. 2.5, p. 263). Each ``M`` source has "one entry for the
source as a whole" and one per component (Sect. 3.2, p. 265), and its
integrated flux is the sum of its components' (p. 264), so loading both
counts it twice. ``E`` sources are not modelled and have no component rows.
(Read in the open copy of the paper in Leiden University's Scholarly
Publications, ``hdl.handle.net/1887/7485``.) The ``row_selection`` option
picks one:

``sources`` (default)
   Each source once as a whole: the ``S``, ``M`` and ``E`` rows (sent to
   VizieR as ``flg1!=C``).
``components``
   Each source once as its components: the ``S``, ``C`` and ``E`` rows (sent
   as ``flg1!=M``). Use it for source structure. Where the fit of an ``M``
   source failed (``flg2 = *``) the catalogue does not establish its
   components' fluxes (Sect. 3.2, p. 266): the 576 ``C`` rows with ``flg2 =
   *`` carry 171.1 Jy, the 272 ``M`` rows with ``flg2 = *`` 270.6 Jy (every
   ``C`` row carries its ``M`` row's flag).
``all``
   Every row of both parts: each ``M`` source and its components, and both
   parts where they overlap, so that emission counts twice.

**The overlap of the parts.** From about +74.5 to +75.8 deg both parts list
the sky, with edges that wander in RA: 659 polar rows have a main row within
30 arcsec. Outside ``all``, a source both parts list loads from the polar
part, the quieter one there (median local noise ``Nse`` 2.4 against 6.7
mJy/beam over each part's rows at +74.5 to +75.8 deg). A main-part source (an
``S`` or ``E`` row, or an ``M`` row with its ``C`` rows) is not loaded when any
of its rows has a polar row within 60 arcsec, and then none of its rows loads,
so a multicomponent source is kept or left out whole in both ``sources`` and
``components``. No other row of either part is dropped, so no catalogued
source is lost. The radius comes from the table: 602 main sources have a
polar row within 25.44 arcsec (their polar/main flux ratio has median 0.946,
what 352 and 325 MHz predict at spectral index -0.7), and no main source has
its nearest polar row between 25.44 and 113.9 arcsec, so any radius in that
gap selects the same sources; 60 arcsec is about one beam. The distance is a
source's: two dropped component rows lie 27.2 and 125.5 arcsec from every
polar row, their ``M`` rows 17.7 and 6.2 arcsec from one.

In ``components`` the polar part does not always give back the flux of what
it replaces. Matching each dropped main source with the polar sources within
60 arcsec of its rows gives 595 groups (CfA, 2026-12-02); in 11 the polar
``S``, ``C`` and ``E`` rows carry less than half the main ones, 1.268 Jy less
in all. The largest is B0342.2+7506 with B0342.3+7506, 753 mJy of main rows,
against polar ``C`` rows of 69 mJy whose fit is flagged (``flg2 = *``).

**Duplicates inside one part.** Neighbouring mosaic frames of one part
overlap too, and the catalogue lists some sources once per frame; no selection
removes these. Counting pairs of rows of one part from different ``Frame``
values with fluxes within a factor 1.5, and the fainter row's ``Sint`` as the
flux loaded twice (whole table, CfA, 2026-12-02):

- ``sources``: main part, 270 pairs within 30 arcsec (38.068 Jy) and 333
  within 60 arcsec (50.859 Jy); polar part, 42 (2.911 Jy) and 51
  (3.411 Jy).
- ``components``: main part, 344 within 10 arcsec (41.881 Jy) and 566
  within 30 arcsec (62.164 Jy); polar part, 79 (4.231 Jy) and 100
  (4.727 Jy).

For example B0816.2+7129 is an ``S`` row of 2,596 mJy in ``WNH70_130`` and,
0.2 arcsec away, a ``C`` row of 2,350 mJy (of a 2,895 mJy ``M`` row) in
``WNH70_117``. The table also has 8 pairs of rows at the same position with
the same ``Sint`` (1.139 Jy; mostly a ``C`` row listed both with and without
its component letter), 6 ``M`` names that occur twice in the main part,
10 rows with ``Sint`` of 0 or below (2 zero, 8 negative, -1.333 Jy in all),
and one ``E`` row of 6,692 Jy, B2321.1+5832 (Cas A). Whether a selection
should drop such duplicates is not yet decided; nothing here does.

Those 602 sources (638 rows) are packaged with the registry
(``radiosim.core.sky.registry.wenss_overlap``), not worked out from the rows
a query returns, so a region loads exactly the rows of the whole-table
selection that lie in it: a cone that holds a main row but not its polar
partner leaves the main row out too. They are dropped from the rows VizieR
returns, so ``max_rows`` counts rows before them. Afterwards no main row has
a polar row within 60 arcsec; one has within 120 arcsec, a 58 mJy main row
where the main part's noise is 15.4 mJy/beam, 114 arcsec from a 43 mJy polar
source, too far apart to be one detection.

Whole table at flux limit 0 (CfA mirror, 2026-11-25): ``sources`` loads
205,999 rows (37,924.9 Jy), ``components`` 217,888 (37,802.0 Jy) and ``all``
229,412 (42,849.5 Jy). In the 1 deg cone at (0, +75.2) deg ``sources`` loads
59 rows (8.811 Jy), where every row is 81 (12.683 Jy).

.. code-block:: python

   from radiosim.core.precision import PrecisionConfig
   from radiosim.core.sky.loaders import load_wenss
   from radiosim.core.sky.operations.region import SkyRegion

   precision = PrecisionConfig.double()
   region = SkyRegion.sky_circle(0.0, 75.2, 1.0)
   stated = dict(
       flux_limit=0.1, flux_quantity="integrated", spectral_index="fixed",
       position_frame="icrs",
       fixed_spectral_index=-0.7, vizier_host="vizier.cfa.harvard.edu",
   )
   sky = load_wenss(
       region=region, row_selection="sources", precision=precision, **stated
   )
   parts = load_wenss(
       region=region, row_selection="components", precision=precision, **stated
   )

.. code-block:: yaml

   sky_model:
     sources:
       - kind: wenss
         options:
           flux_limit: 0.1
           row_selection: components
           vizier_host: vizier.cfa.harvard.edu
           flux_quantity: integrated
           position_frame: icrs
           spectral_index: fixed
           fixed_spectral_index: -0.7

MALS DR1 Catalog
^^^^^^^^^^^^^^^^

``load_mals(release="dr1")`` (YAML ``kind: mals_dr1``) loads the MeerKAT
Absorption Line Survey DR1 catalogue (Deka et al. 2024, ApJS 270, 33; VizieR
``J/ApJS/270/33``, table ``catalog``). The default release of ``load_mals``
is DR2, described in the next section. The DR1 table has 735,646 rows,
those of the SPW2 catalogue (495,325 sources at 1006.0 MHz over 2289 deg2)
and of the SPW9 catalogue (240,321 sources at 1380.9 MHz over 1132 deg2),
each built from 391 pointings. The two are interleaved: in record order
(``recno``) the table runs through 164 stretches of one window, the first
19,048 records SPW9 (CfA, 2026-12-02). Which rows load is set in the
registry entry ``VIZIER_POINT_CATALOGS["mals_dr1"]``.

**One spectral window per load.** ``SPW/WB`` says which window a row comes
from ("LSPW_2 and LSPW_9 correspond to SPW2 and SPW9 of the L band", VizieR
note 2). A source seen in both windows has a row in each, so loading both
would sum it twice. The ``row_selection`` option picks one:

``spw2`` (default)
   ``SPW/WB = LSPW_2``, 976.4-1036.5 MHz, image reference frequency
   1006.0 MHz. This is the paper's reference catalogue, with the larger area
   and the spectral-index analysis (Deka et al. 2024, Sects. 2 and 5.2).
``spw9``
   ``SPW/WB = LSPW_9``, 1350.9-1411.0 MHz, image reference frequency
   1380.9 MHz. The paper uses this window for its astrometry and flux-scale
   comparison with NVSS (Sects. 2 and 4).

**Each row at its own frequency.** ``Freq`` is the "reference frequency of the
continuum image" of the row's pointing in its window, 1005.88-1006.14 MHz in
SPW2 and 1380.75-1381.11 MHz in SPW9. It is each loaded source's ``ref_freq``,
read as VizieR prints it (``F7.2`` MHz; VizieR serves it in single precision,
so it is rounded back to its two declared decimals). ``Flux`` ("total
integrated flux density") is measured at that frequency. The model's
``reference_frequency``, the flux limit and the provenance
``flux_completeness_freq_hz`` are at the window's nominal frequency (1006.0 or
1380.9 MHz). The spectral index is ``SpMALS``, which is the two-point index
between the TGSS ADR1 flux at 147 MHz and the row's own ``Flux`` at its own
``Freq``. Recomputed from TGSS for 12 rows of a 30 arcmin cone, it matches to
1e-4, so
``S(nu) = Flux * (nu / Freq) ** SpMALS`` passes through both measurements.
Rows without ``SpMALS`` (most rows; only TGSS-matched sources have one) take
the stated ``missing_spectral_index``.

**Flagged and noisy pointings.** Deka et al. 2024 mark 14 pointings in their
Table 5 (VizieR ``tablea1`` column ``flag``): 12 with a star for "unusually
high rms in the SPW2 images" (Sect. 5.2.1), which ``flagged_pointings``
applies in SPW2, and 2 with a dagger, J0211+1707 and J1833-2103, "the
pointings with extreme flux density offsets" (Sect. 5.3), applied in both
windows. ``flagged_pointings: exclude`` drops their rows and their sky
claims; ``include`` loads them, and the report names them with their rows
and flux. Of a source several pointings detect, the one nearest its centre
is kept unless that pointing's ``sigma20`` is more than ``winner_noise_ratio``
(3 unless stated) times the quietest member's: J223634.03-143321.7 and
J223821.87-135228.1 lie nearest the starred J223826.48-134422.6 (SPW2
``sigma20`` 2529.75 uJy/beam), whose rows read 44.1 and 41.9 mJy against 606.6
and 620.2 mJy from the next pointings and 541.9 and 476.8 mJy in NVSS at 1.4
GHz (CfA, 2026-12-03). DR2 keeps the nearest-centre detection unless a ratio is
stated: in cones of 1.2 deg at its 20 noisiest pointings the ratio-3 rule chose
another copy in 25 groups with an NVSS match of at least 10 mJy, and that copy
was nearer NVSS (scaled with index -0.7) in 9 of them.

**Overlapping pointings.** Each window's catalogue lists a source once for
every pointing that detected it, and no DR1 column links the repeats (``ID``
is a row number). Far from its centre, an image also lists a bright source
as several rows tens of arcseconds from where a nearer image lists it, which
no match radius can link. Two rules, in each window's own
``VIZIER_POINT_CATALOGS["mals_dr1"].row_selections[w].repeat_detections``,
load each source and each piece of sky from one pointing:

1. *Repeats.* Every row has a match radius: 6 arcsec, or, for a
   multi-Gaussian source (``Scode = M``), half its fitted major axis
   ``MajFWHM`` when that is larger. The 6 arcsec radius is the paper's
   SPW2-SPW9 match radius (Sect. 5.2) and the smallest separation of two
   sources within one image (``SepNN >= 0.1`` arcmin). Half the major axis is
   the paper's rule for ``M``-type sources: "We use a crossmatching radius
   equal to half the Maj parameter of the SPW2 source" (Sect. 5). Two rows
   from *different* pointings are linked when their separation is within the
   larger of their radii; linked rows, directly or through other rows, form
   a group, and the group keeps only its rows from the pointing whose
   detection is nearest its own pointing centre (smallest ``SepPtg``; on a
   tie, the pointing name that sorts first), since rms noise and systematic
   errors grow with distance from the pointing centre (Sect. 3.2). Rows of
   one pointing are never linked to each other, and a group keeps every row
   of the chosen pointing.
2. *Coverage.* A row kept by the groups is then dropped when another
   pointing's image in the same window covers its position and that
   pointing's centre is nearer to it than its own pointing's centre, unless
   that pointing has a row in its group (which already chose between them)
   or its ``sigma20`` in the window is more than 3 times that of the row's
   own pointing (a much noisier image lists little of the sky it covers).

DR1's images end where the primary-beam correction stops: "we adopted a cut
off value of 0.05 which resulted in primary beam corrected SPW9 and SPW2
images of extent ~1.92 deg and ~2.73 deg in diameter, respectively" (Deka et
al. 2024, Sect. 3.2), inside the "6k x 6k continuum images with a pixel size
of 2 arcsec" (Sect. 2). On the whole table the rows of every pointing fill
the same ellipse about its centre in its SIN plane, longer north-south than
east-west, so that ellipse is each image's footprint: semi-axes 4920 x 5146
arcsec (82.00 x 85.77 arcmin, east x north) in SPW2 and 3465 x 3618 arcsec
(57.75 x 60.30 arcmin) in SPW9, the smallest such ellipse holding every row
of the window, rounded up to the arcsecond. Its east-west axes are the
paper's diameters; the rows end at ``SepPtg`` 85.75 and 60.25 arcmin. Each
``Pointing`` name is its centre ("Pointing ID based on R.A. and declination
(J2000) of the bright radio source at the center of the pointing", note G1;
on every row it equals ``SepPtg`` to 1.01 arcsec). The 391 names of the
pointing table ``J/ApJS/270/33/tablea1`` and each pointing's ``sigma20`` in
each window ("RMS noise at a cumulative fraction of 0.2 of the rms noise
distribution of the primary beam-corrected rms image"; one value per
pointing and window on every row) are packaged with the registry, so the
rule does not depend on which pointings have rows in a loaded region; a row
of a pointing not among them raises.

Measured on the whole DR1 table (downloaded from the IDIA VizieR mirror on
2026-11-25 UTC, no flux limit):

- **SPW2:** the repeat rule keeps 478,591 of 495,325 rows (3987.445 Jy) in
  16,364 groups and the coverage rule 477,126 (3980.923 Jy).
- **SPW9:** 235,008 of 240,321 rows (1683.510 Jy) in 5,263 groups, then
  234,492 (1682.194 Jy).

Two measures of what is still loaded twice. The *fragment measure* counts a
loaded row whose nearest other pointing centre is at least 5 arcmin nearer
than its own, where that pointing lists a brighter row within 100 arcsec but
none within 6 arcsec. The *listing measure*, which uses neither centres nor
the links, takes each bright position (rows of at least 20 mJy, brightest
first, none within 90 arcsec of another) and adds up the loaded flux within
90 arcsec above the most any single pointing lists there. "Worst cone" is
the largest share of the loaded flux in a 0.25, 0.5 or 1 deg cone.

============================ ============================= ============================
Window                       Fragment measure              Listing measure
============================ ============================= ============================
SPW2, repeat rule only       495 rows, 3.529 Jy;           1.120 Jy (0.028%);
                             27.6 / 24.2 / 17.9%           19.2 / 9.9 / 3.7%
SPW2, both rules             23 rows, 0.119 Jy (0.003%);   0.059 Jy (0.001%);
                             6.1 / 1.9 / 0.9%              6.1 / 1.0 / 0.4%
SPW9, repeat rule only       128 rows, 0.478 Jy;           0.373 Jy (0.022%);
                             21.9 / 8.9 / 4.1%             14.1 / 8.7 / 2.4%
SPW9, both rules             none                          0.013 Jy (0.001%);
                                                           1.1 / 0.4 / 0.2%
============================ ============================= ============================

Before the coverage rule the worst region was around J195302.23-203633.0,
whose rows 59-78 arcmin out include the 484.6 mJy fragment of J1955-1926
(1373.4 mJy in J195243.90-193623.7); its five fragments (591.0 mJy) no
longer load. What is left in SPW2 lies 22-56 arcmin from pointings Deka et
al. flag for problematic SPW2 images (``*`` in ``tablea1``; the worst cones
at (191.73, -4.59), (298.87, -20.37) and (339.33, -14.63) deg, near
J124448.99-044610.2, J195302.23-203633.0 and J223826.48-134422.6), where
the noise condition lets the quieter, farther image's rows stand.

What the coverage rule can lose: of the 1,465 SPW2 rows (6.523 Jy) and 516
SPW9 rows (1.316 Jy) it drops, 588 (1.469 Jy) and 238 (0.505 Jy) have no row
of the claiming pointing within 100 arcsec. Of those of at least 3 mJy, 5 of
65 (SPW2) and 4 of 32 (SPW9) have an NVSS (or, south of -40 deg, SUMSS)
source within 30 arcsec, 25.2 and 32.6 mJy at their MALS reading; loaded
rows of matched flux and ``SepPtg`` have one 59-100% of the time. None of the
8 above 50 mJy has one within 60 arcsec. Without the noise condition the
rule would also drop 171 rows of at least 3 mJy (2.863 Jy) under much
noisier pointings, 124 of them with a survey source (2.641 Jy), most under
J223826.48-134422.6 and J002546.66-124725.2. The ratio 3 is a judgement:
2 leaves 44 SPW2 fragment rows (0.205 Jy) and 5 leaves 19 (0.110 Jy).

A group is still kept from its nearest detection whatever that pointing's
noise. In 156 SPW2 groups (7.026 Jy kept) it is more than 3 times noisier
than another of the group's pointings, whose detections total 6.903 Jy.

The flux limit and ``max_rows`` are applied by VizieR to individual
detections before the rules, and ``max_rows: N`` can load fewer than N
sources. Where a source's nearer detection is below the limit, its pointing
still covers the sky there, so usually nothing loads, as when the unlimited
load is cut at the limit; only rarely does the other pointing's detection
load (at 5 mJy in SPW2, 5 rows of 325 such groups). A region usually loads
the rows a larger cone loads inside it (over 1,200 cones, boxes and unions
inside 120 one-degree cones, at flux limits 0 and 10 mJy, in both windows,
no row differed), but not exactly: when a region's edge passes between a
source's detections, a few arcseconds apart, the detection inside it can
load alone. On the whole table this can happen to 169 rows (7.45 Jy; 164 in
SPW2, 5 in SPW9), 159 of them because of the noise condition (every pointing
that would claim them is more than 3 times noisier); and 8 loaded
rows (0.02 Jy) are dropped when the region holds them without the group's
detection from a nearer pointing.

.. code-block:: python

   from radiosim.core.precision import PrecisionConfig
   from radiosim.core.sky.loaders import load_mals
   from radiosim.core.sky.operations.region import SkyRegion

   precision = PrecisionConfig.double()
   region = SkyRegion.sky_circle(169.7877, -6.0254, 0.5)
   stated = dict(
       release="dr1", flux_limit=1e-3, flux_quantity="integrated",
       position_frame="icrs",
       spectral_index="catalogue", missing_spectral_index=-0.75,
       flagged_pointings="exclude", vizier_host="vizier.cfa.harvard.edu",
   )
   spw2 = load_mals(
       region=region, row_selection="spw2", precision=precision, **stated
   )
   spw9 = load_mals(
       region=region, row_selection="spw9", precision=precision, **stated
   )

.. code-block:: yaml

   sky_model:
     sources:
       - kind: mals_dr1
         options:
           flux_limit: 0.001
           row_selection: spw9
           vizier_host: vizier.cfa.harvard.edu
           flux_quantity: integrated
           position_frame: icrs
           spectral_index: catalogue
           missing_spectral_index: -0.75
           flagged_pointings: exclude

or, equivalently, through the typed ``mals`` entry:

.. code-block:: yaml

   sky_model:
     sources:
       - kind: mals
         release: dr1
         flux_limit: 0.001
         row_selection: spw9
         vizier_host: vizier.cfa.harvard.edu
         flux_quantity: integrated
         position_frame: icrs
         spectral_index: catalogue
         missing_spectral_index: -0.75
         flagged_pointings: exclude

``row_selection`` takes the selections of the release it is given with: a
DR2 selection (``real``, ``all``) with ``release: dr1`` or ``kind: mals_dr1``,
or a DR1 window with DR2, is rejected when the configuration is read.

The window used is recorded in ``provenance.notes``, for example
``vizier/mals_dr1 (row_selection=spw2)``.

MALS DR2 Catalog
^^^^^^^^^^^^^^^^

``load_mals()`` (release ``"dr2"``, the default; YAML ``kind: mals`` or
``kind: mals_dr2``) loads the MeerKAT Absorption Line Survey DR2 wideband
continuum catalogue (Wagenveld et al. 2024, A&A 690, A163; VizieR
``J/A+A/690/A163``, table ``all``). The table has 971,980 rows from 391
L-band pointings over 4344 deg2, each pointing imaged with multi-term
multi-frequency synthesis centred on 1.27 GHz. The ``gauss`` table of the same
catalogue lists the 1,142,084 Gaussian components the rows are fitted with;
it is not read. Which rows load is set in the registry entry
``VIZIER_POINT_CATALOGS["mals_dr2"]``.

**Rows flagged as false detections.** ``Real`` is the catalogue's "False
detection flag (False: artifact, True: ok)". The paper flags sources "located
within 10 times the major axis of the restoring beam that have a peak flux
density of less than 5% that of the bright source" around each bright source,
which gives 58,122 rows (6%), "with 76% of false detections at S/N < 8"
(Sect. 2.1.4); its own analysis sample has "false detections removed"
(Sect. 4.1). The ``row_selection`` option picks the rows:

``real`` (default)
   ``Real = true``: 913,858 rows.
``real_within_1.1deg``
   ``Real = true`` and ``DistPtg <= 66`` arcmin, the paper's own sample: "we
   limit the inclusion of sources out to a radius of 1.1 deg from each MALS
   pointing centre ... With this cut and false detections removed, we are
   left with 780,224 sources" (Sect. 4.1), where the primary beam is above
   5%. It leaves out the sky that only the outer parts of the images cover,
   where fluxes read high (see below), and with it 110,036 real rows
   (4055.971 Jy) that no other pointing's image covers.
``all``
   Every row, flagged ones included. The flag is a heuristic around bright
   sources, so it can also flag a faint real source next to a bright one.

**Each row at its own frequency.** ``RefFreq`` is the "reference frequency of
the image" of the row's pointing, 1270.421-1270.748 MHz over the whole table
(one value per pointing). It is each loaded source's ``ref_freq``, read as
VizieR prints it (``F14.9`` MHz). ``FluxTot`` ("total flux density of
Gaussian components") and ``SpIndex`` (the spectral index from the wideband
images, corrected for the wideband primary beam, Sect. 2.1.1) refer to that
frequency, so ``S(nu) = FluxTot * (nu / RefFreq) ** SpIndex``. The model's
``reference_frequency``, the flux limit's nominal frequency and the
provenance ``flux_completeness_freq_hz`` are the paper's central frequency,
1270 MHz; the flux limit itself is applied to each row's ``FluxTot``. Rows
without ``SpIndex`` (16,515 of 971,980) take the stated
``missing_spectral_index``. The paper recommends the two-window index
(``Spectral_index_spwfit``) below S/N 50 and advises caution with ``SpIndex``
more than about a degree from the pointing centre; ``SpIndex`` ranges from
-10.66 to +15.44 over the table, and 28,289 rows lie outside -3 to +2.
``spectral_index: screened`` applies such criteria as stated numbers. Measured
on CfA (2026-12-03, three cones, 6,840 rows), 29% of the 431 indices outside
-2.5 to +1.5 have ``e_SpIndex`` below 0.2, so the error criterion alone does
not remove them; and in a 2 deg cone 577 of 670 ``SpIndexfit`` values beyond
+/-10 are not flagged -999 but have an error of 1 or more, which an error
criterion does remove.

**Overlapping pointings.** The catalogue lists a source once for every
pointing that detected it ("The catalogue structure matches the one defined
for MALS DR1", Sect. 2.1.6), and no column links the repeats. Far from its
centre, an image also lists a bright source as several rows 20-75 arcsec
from where a nearer image lists it, which no match radius can link. Two
rules, both in ``VIZIER_POINT_CATALOGS["mals_dr2"].repeat_detections``, load
each source and each piece of sky from one pointing:

1. *Repeats.* Every row has a match radius: 8 arcsec, or, for a
   multi-Gaussian source (``SCode = M``), its fitted major axis ``MajFWHM``
   when that is larger. Two rows from *different* pointings are linked when
   their separation is within the larger of their radii; linked rows,
   directly or through other rows, form a group, and the group keeps only
   its rows from the pointing whose detection is nearest its own pointing
   centre (smallest ``DistPtg``; on a tie, the pointing name that sorts
   first). Rows of one pointing are never linked to each other.
2. *Coverage.* A row kept by the groups is then dropped when another
   pointing's image covers its position and that pointing's centre is
   nearer to it than its own pointing's centre, unless that pointing has a
   row in its group (which already chose between them) or its ``sigma20``
   is more than 5 times that of the row's own pointing (a much noisier image
   lists little of the sky it covers). Each image is 6000 x 6000 pixels of
   2 arcsec (Sect. 2), so it covers the square of half side 100 arcmin about
   its centre in the image's SIN projection; every row of the table lies
   inside its own image's square. Each ``Pointing`` name is its centre
   (``JHHMMSS.ss+DDMMSS.s``; on every row it equals ``DistPtg`` to
   0.74 arcsec), and the 391 names and each pointing's ``sigma20`` are
   packaged with the registry (``registry/mals_dr2_pointings.py``), so the
   rule does not depend on which pointings have rows in a loaded region; a
   row of a pointing not among them raises.

``sigma20`` is each image's noise: VizieR's "RMS noise value at a cumulative
fraction of 0.2 of the rms noise distribution of the image", which the paper
defines as "the rms value at 20% of the cumulative rms coverage, which is
also stored in the sigma_20 column of the catalogue", derived from the
PyBDSF rms map of the primary-beam-corrected wideband image cut off at
1.1 deg from the pointing centre (Sect. 2.2), in uJy/beam (Table B.1;
VizieR gives no unit). Every row of a pointing prints the same value. It
ranges from 11.61 (J233913.22-552350.4) to 384.72 uJy/beam
(J124448.99-044610.2), median 26.07, and the paper counts the 41 pointings
above 45 uJy/beam as low quality. DR1's ``sigma20`` is the same statistic of
DR1's single-window images and reads a median 2.5 (SPW2) and 2.0 (SPW9)
times DR2's for the same pointing, so DR2 uses its own values.

Measured on the whole table (downloaded from the IDIA VizieR mirror on
2026-11-21 UTC, ``Real = true``, no flux limit):

- Single-Gaussian repeat pairs end by 6 arcsec: 23,011 cross-pointing pairs
  of ``S`` rows lie within 6 arcsec, 16 between 6 and 10 arcsec. Two real
  ``S`` rows of one pointing are never closer than 8.33 arcsec (restoring
  beams 7.3-15.4 arcsec), so 8 arcsec links no two sources an image
  separates. Positional errors are 0.38 / 0.59 arcsec (RA / Dec, median) and
  1.8 / 2.1 arcsec at the 99th percentile. With the coverage rule, any radius
  from 6 to 10 arcsec gives the same sky.
- For ``M`` rows, pairs beyond 6 arcsec were compared with chance pairs of
  distinct sources, estimated from same-pointing pairs. Within half the
  larger ``MajFWHM`` 97-100% are repeats, 93% at 0.5-0.6, 85% at 0.6-0.7 and
  41% at 0.9-1.0; by flux the repeats outweigh the chance pairs up to the
  full ``MajFWHM`` (0.44 against 0.16 Jy at 0.9-1.0) and not beyond it
  (0.63 against 0.78 Jy at 1.0-1.25).
- A detection's flux grows with its distance from its own pointing centre.
  Over groups of one row in each of two pointings whose nearer detection is
  within 45 arcmin of its centre (no S/N cut), the farther detection's flux
  is a median 1.02 times the nearer one at 2-30 arcmin, 1.21 at 45-60, 1.52
  at 75-90 and 1.86 at 120-145 arcmin. In the 83 groups with exactly one
  detection within 2 arcmin of its own pointing centre, keeping the smallest
  ``e_FluxTot`` instead of the nearest centre would pick another detection
  in 7.

Measured on the whole table again (IDIA mirror, 2026-11-25 UTC, no flux
limit), with the loader giving exactly these rows, also with the table
shuffled: the repeat rule keeps 884,329 of the 913,858 real rows
(7000.997 Jy) and the coverage rule 882,046 (6982.505 Jy); with
``row_selection: all``, 937,653 of 971,980 (7162.941 Jy), and with
``real_within_1.1deg`` 761,183 of 780,224 (2628.240 Jy). The coverage rule
removes 2,283 real rows (18.492 Jy); in 605 of them (6.072 Jy) no claiming
pointing lists a row within 100 arcsec.

**The noise ratio.** Without the noise condition the rule removed 2,344
real rows (19.923 Jy), 663 of them (7.448 Jy) where the claiming pointing
lists nothing within 100 arcsec, 58 (1.376 Jy) under J124448.99-044610.2
alone. The ratio was chosen on the whole table. With the measures below,
for the ``real`` selection:

========== ============ ============ ============ ============= ====================
Ratio      Loaded (Jy)  Given back   Fragment     Listing       Lost rows >= 3 mJy
                        (rows, Jy)   measure      measure       (survey-confirmed)
========== ============ ============ ============ ============= ====================
none       6981.074     0            0            0.073 Jy      325 (69, 2.047 Jy)
1.5        6985.065     337, 3.990   1.173 Jy     0.549 Jy      231 (23, 0.600 Jy)
2          6983.303     136, 2.229   0.336 Jy     0.077 Jy      259 (31, 0.779 Jy)
3          6982.517     62, 1.442    0.054 Jy     0.073 Jy      279 (35, 0.886 Jy)
5 (used)   6982.505     61, 1.431    0.054 Jy     0.073 Jy      280 (35, 0.886 Jy)
10         6982.505     61, 1.431    0.054 Jy     0.073 Jy      280 (35, 0.886 Jy)
========== ============ ============ ============ ============= ====================

Every ratio from 3.5087 up to, not including, 10.7933 gives the same sky.
Both ends are ratios of two pointings' packaged ``sigma20``, and a pointing
whose ``sigma20`` is exactly the ratio times the row's own claims. From
10.7933 J124448.99-044610.2 claims the 46 rows of J125203.09-040638.5 again
(0.941 Jy), and from 11.4141 also the 15 of J124604.15-073047.4 (0.489 Jy;
measured in a 2.5 deg cone about J124448.99-044610.2, CfA, 2026-12-02).
Below 3.5087 one more row loads, an 11.7 mJy row of J132846.53-485638.7 that
J132132.30-455401.8 (3.509 times noisier) covers and that SUMSS does not
list within 60 arcsec; below 3 the fragment measure grows (0.336 Jy at 2,
1.173 Jy at 1.5). The 61 rows given back at 5 are all in sky
J124448.99-044610.2 claimed (46 of J125203.09-040638.5, 15 of
J124604.15-073047.4); 48 are above 3 mJy and 34 of those have an NVSS
source within 30 arcsec (1.161 Jy at their MALS reading, 0.599 Jy by NVSS).
With ``all`` the cone about J124448.99-044610.2 gives back 76 rows
(1.507 Jy) at 5 and has the same upper edges (10.7933 and 11.4141); its lower
edge was not measured. ``real_within_1.1deg`` gives back 12 rows (0.028 Jy)
at 5.

Residual double counting, measured two ways that do not use the rule:

- The *fragment measure* counts a loaded row when a pointing whose centre is
  nearer to it lists a brighter row of the selection within 100 arcsec but
  none within the match radius (8 arcsec, or ``MajFWHM`` of an ``M`` row).
  After the repeat rule alone it finds 1,442 rows (10.695 Jy, 0.153%), worst
  cones 48.0 / 32.2 / 15.0%; with the coverage rule but no noise condition
  none; it now finds the 3 rows
  (0.054 Jy, 0.001% of the loaded flux) the condition gives back at
  (191.61, -4.25) deg: J125203.09-040638.5 lists a 192.8 mJy source
  84 arcmin from its centre also as three rows 37-71 arcsec away (16.4-20.4
  mJy), and J124448.99-044610.2, which keeps the source (159.1 mJy,
  40 arcmin from its centre), lists none of them. Worst cones 21.6%
  (0.25 deg), 3.9% (0.5 deg) and 1.1% (1 deg) of the loaded flux there.
  With ``all``: 18 rows (0.131 Jy), 26.8 / 8.2 / 2.6%, all in the same
  sky; with ``real_within_1.1deg`` none.
- The *listing measure*, which uses neither centres nor the links, takes
  each bright position (loaded rows of at least 20 mJy, brightest first,
  none within 180 arcsec of another) and adds up the loaded flux within
  90 arcsec above the most any single pointing lists there. After the
  repeat rule alone it finds 4.057 Jy; now 0.073 Jy at 3 positions (0.001%),
  with or without the noise condition;
  worst cones 19.98 / 11.10 / 3.08% at (312.0790, -17.0193) deg, where
  three rows of J204737.66-184141.6 100 arcmin from its centre (70.5 mJy)
  load beside a 220.9 mJy row of J204439.43-182852.2 102 arcmin from its
  own, and neither pointing claims the other's rows. At (191.61, -4.25) the
  loaded flux (213.4 mJy) is below
  what J125203.09-040638.5 alone lists (247.1 mJy). ``all``: 0.081 Jy at
  6 positions (0.077 Jy at 5 without the condition; remeasured on the
  whole table, CfA, 2026-12-02); ``real_within_1.1deg``:
  below 0.0001 Jy.

Real sky the rule can lose: every dropped row of at least 3 mJy where no
claiming pointing lists a row within 100 arcsec was looked up in NVSS (or,
south of -40 deg, SUMSS) through the IDIA mirror, against a matched control
of loaded rows of the nearest flux and ``DistPtg``. Of the 280 such rows,
10 of 128 at 3-10 mJy, 20 of 126 at 10-50 mJy and 5 of 26 above 50 mJy have
a survey source within 30 arcsec (35 rows, 0.886 Jy at their MALS reading,
0.365 Jy by the survey), against 39%, 79% and 96% of the controls. Without
the noise condition it was 69 of 325 (2.047 and 0.963 Jy). Where the
nearest pointing lists a source only as a ``Real = false`` row, ``real``
drops the farther pointings' detections of it too. No source is kept from
two pointings within a group.

A group is still kept from its nearest detection whatever that pointing's
noise: in 59 groups (2.634 Jy kept) it is more than 3 times noisier than
another of the group's pointings, whose detections total 2.759 Jy; of the
57 with a survey source within 30 arcsec, the quieter reading is the nearer
one to it in 20. The 41 pointings with ``sigma20`` above 45 uJy/beam load
12,737 rows above 5 mJy, 10,637 (84%) with a survey source within 30 arcsec
(87% for the other pointings), and 40.629 Jy without one.

The flux limit and ``max_rows`` are applied by VizieR to individual
detections before the rules, as for DR1. Where a source's nearer detection
is below the limit, its pointing still covers the sky there, so usually
nothing loads, as when the unlimited load is cut at the limit: at 5 mJy, 4
of 1,187 such groups load another pointing's detection, and a 5 mJy load
has 6 rows (0.057 Jy) more and 1 (0.037 Jy) fewer than the unlimited load
cut at 5 mJy (0 at 1 mJy); a 100 mJy load has 2 rows (0.216 Jy) more and
none fewer than the unlimited load cut at 100 mJy (``real``, whole table,
CfA, 2026-12-02). ``max_rows: N`` can load fewer than N sources: the
recorded 25-row answer for ``all`` with no region (CfA, 2026-12-01; the test
fixture ``mals_dr2.vot``) loads 12. A region usually loads the rows a larger cone loads
inside it: over 1,920 loads of cones, boxes and unions inside 40
one-degree cones, at flux limits 0 and 10 mJy, in all three selections, no
row differed. It is not exact: when a region's edge passes between a
source's detections, the detection inside it can load alone. On the whole
``real`` table this can happen to 73 rows (3.094 Jy), 59 of them because of
the noise condition (every pointing that would claim them is more than 5
times noisier), and 11 loaded rows (0.084 Jy) are dropped when the region
holds them without the group's detection from a nearer pointing.

.. code-block:: python

   from radiosim.core.precision import PrecisionConfig
   from radiosim.core.sky.loaders import load_mals
   from radiosim.core.sky.operations.region import SkyRegion

   precision = PrecisionConfig.double()
   region = SkyRegion.sky_circle(169.7877, -6.0254, 0.5)
   stated = dict(
       flux_limit=1e-3, flux_quantity="integrated", spectral_index="screened",
       position_frame="icrs",
       missing_spectral_index=-0.75, min_signal_to_noise=50.0,
       max_pointing_distance_arcmin=60.0, vizier_host="vizier.cfa.harvard.edu",
   )
   real = load_mals(
       region=region, row_selection="real", precision=precision, **stated
   )
   every_row = load_mals(
       region=region, row_selection="all", precision=precision, **stated
   )

.. code-block:: yaml

   sky_model:
     sources:
       - kind: mals_dr2
         options:
           flux_limit: 0.001
           row_selection: all
           vizier_host: vizier.cfa.harvard.edu
           flux_quantity: integrated
           position_frame: icrs
           spectral_index: screened
           missing_spectral_index: -0.75
           min_signal_to_noise: 50
           max_pointing_distance_arcmin: 60

The selection used is recorded in ``provenance.notes``, for example
``vizier/mals_dr2 (row_selection=real)``.

Global Sky Model (GSM)
^^^^^^^^^^^^^^^^^^^^^^

The Global Sky Model provides diffuse emission.

.. code-block:: python

   import numpy as np
   from radiosim.core.precision import PrecisionConfig
   from radiosim.core.sky.loaders import load_diffuse_sky

   precision = PrecisionConfig.double()
   frequencies = np.linspace(100e6, 200e6, 11)  # Hz
   sky = load_diffuse_sky(
       model="gsm2008",
       frequencies=frequencies,
       nside=64,
       output_frame="icrs",
       precision=precision,
   )

Configuration:

.. code-block:: yaml

   sky_model:
     flux_unit: "Jy"
     sources:
       - kind: gsm2008
         options:
           nside: 64
           output_frame: icrs

Stated choices, precision and the CMB
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Every pygdsm load refuses a frequency outside the model's range
(``freq_range_hz`` of ``get_diffuse_model_info``: GSM2008 10 MHz to 94 GHz,
GSM2016 10 MHz to 5 THz, LFSM 10 to 408 MHz, Haslam 10 MHz to 100 GHz), and
``radiosim validate`` reports a source whose model does not cover every
observation channel. The Haslam range is RadioSim's own; pygdsm sets none for
it.

``haslam_spectral_index`` is required for ``haslam`` and has no default: the
brightness-temperature index ``beta`` of the one power law
``T(nu) = T_408 (nu / 408 MHz)**beta`` that carries the 408 MHz map to every
frequency. pygdsm uses -2.6; the measurements its documentation lists run
from -2.46 to -2.61 between 50 and 190 MHz (EDGES, by sidereal time) and
-2.85 to -2.91 between 0.4 and 44 GHz (C-BASS). -2.5 against -2.6 changes the
map by a factor 0.81 at 50 MHz.

``cmb_brightness`` states how the CMB at ``T0 = 2.725 K`` (pygdsm's value)
enters these Rayleigh-Jeans maps, with ``x = h nu / (k T0)`` and CODATA 2018
constants:

* ``rayleigh_jeans``: as its Rayleigh-Jeans brightness ``T0 x / (exp(x) - 1)``,
  2.7214 K at 150 MHz and 1.0650 K at 94 GHz;
* ``thermodynamic``: as ``T0`` itself. It exceeds the Rayleigh-Jeans
  brightness by 0.24 mK at 10 MHz, 3.6 mK at 150 MHz and 1.66 K at 94 GHz;
* ``linearized``: as ``T0 x**2 exp(x) / (exp(x) - 1)**2``, the brightness of a
  small CMB temperature change applied to the whole of ``T0``: 2.7250 K at
  150 MHz, 2.7249 K at 1 GHz, 2.6625 K at 30 GHz and 2.1795 K at 94 GHz.

The three differ by less than 0.01 K up to 408 MHz (0.024 K at 1 GHz). Which
one pygdsm itself uses depends on the model: GSM2008's ``include_cmb`` adds ``thermodynamic``,
GSM2016's adds ``linearized`` (pygdsm's ``K_CMB2MJysr(T0, nu)``), and the 2.725 K
pygdsm removes from the 408 MHz Haslam map and from every LFSM map is
``thermodynamic``. So ``thermodynamic`` reproduces pygdsm for gsm2008, haslam
and lfsm, and ``linearized`` for gsm2016.

``cmb_brightness`` is required when ``include_cmb`` adds the CMB, and for
``haslam`` and ``lfsm`` whether or not it does: under ``rayleigh_jeans`` or
``linearized`` RadioSim replaces the 2.725 K pygdsm removed by that form's
brightness (``2.725 K - T_RJ`` is 9.8 mK at 408 MHz, carried by the Haslam
power law). RadioSim adds the CMB itself and never uses pygdsm's
``include_cmb``. The provenance notes name the index and the CMB form.

GSM2016 is evaluated by RadioSim from pygdsm's own PCA components, in
float64, and converted from MJy/sr to K_RJ with CODATA 2018 constants.
pygdsm's ``generate`` rounds the sum to float32 (5.96e-8 relative, 4.9 K on
the 10 MHz map) and converts with a truncated ``k`` and ``c`` that bias the
result by -3.78e-6. The frequency is converted to GHz through astropy units,
as pygdsm does, and the float64 sum rounded to float32 equals pygdsm's
``generate`` bit for bit in all 60 cases measured (hi and low resolution,
pchip and cubic, 15 frequencies from 10 MHz to 5 THz).

The provenance notes of a ``pysm3`` load name the PySM3 release and count how
many of the values it emitted (native units, every Stokes row and frequency)
are exact float32 numbers. When all of them are, the load carries no more than
float32 precision, about 6e-8 relative, whatever the precision preset. On
PySM3 3.4.0 that holds for ``s1``, ``d1`` and ``s1`` + ``c1`` (PySM3 sums the
components in float32) and for none of ``c1``'s values, although the returned
array is float64 in every case. PySM3's changelog lists "Make sure models are
evaluated in double precision" (galsci/pysm pull request 196) under 3.4.1; the
pull request changes the CMB, CO line, dust, interpolating, power-law,
spinning-dust and WebSky models. RadioSim therefore requires PySM3 3.4.1 or
later: on 3.4.6 no value of ``s1`` at 30 GHz is an exact float32 number, in I, Q
or U (NSIDE 32), where on 3.4.0 all are. The template maps themselves remain
float32 files. None of the
PySM3 presets carries the 2.725 K CMB monopole: ``c1`` to ``c4`` are
zero-mean anisotropy maps, so a load of CMB presets alone is
``mean_subtracted`` and any other load ``absolute_no_cmb``, with a note.
(``tsz1`` and ``ksz1``, the SZ distortions, are not CMB-class presets and load
as ``absolute_no_cmb``.)

Two consequences for combining models. First, the combination refuses a
``mean_subtracted`` model beside an absolute one under every
``mixed_model_policy``, so a CMB-only PySM3 load (``c1``) cannot be combined
with a pygdsm template or a catalogue as it stands, although adding a
zero-mean anisotropy map to an absolute map is well defined; load ``c1``
together with the foreground presets in one ``pysm3`` source, or relabel it
before combining with ``with_monopole(sky, 0.0, "absolute_no_cmb")``, which
keeps the map. (``with_monopole`` adds one scalar to every channel, so it
cannot add a CMB monopole whose Rayleigh-Jeans brightness changes with
frequency.) Second, the CMB form is
recorded only in the provenance notes: two models labelled
``absolute_with_cmb`` are combined whether their CMB is ``rayleigh_jeans``,
``thermodynamic`` or ``linearized``, so state the same form for every source
that adds the CMB.

Output frame
^^^^^^^^^^^^

pygdsm (GSM2008, GSM2016, LFSM, Haslam) and PySM3 write their maps on
Galactic HEALPix pixels. ``load_diffuse_sky`` and ``load_pysm3``, their
``kind: diffuse_sky`` / ``kind: pysm3`` blocks and the diffuse aliases
(``gsm2008``, ``haslam``, ...) take a required ``output_frame``, with no
default:

* ``galactic`` keeps the Galactic pixels. The native map is averaged down to
  ``nside`` (``healpy.ud_grade``) with no rotation and no interpolation, and
  the map is labelled Galactic. This is the exact route: each output pixel is
  the native area average. The HEALPix solver carries Galactic pixel centres
  and the Galactic Q/U basis to the sky through astropy, as it does ICRS ones.
* ``icrs`` rotates the map into ICRS at ``working_nside`` and then averages
  it down to ``nside``. Stokes I is rotated by pixel (each ICRS pixel centre
  is carried into Galactic and the map is read there by bilinear
  interpolation); PySM3's Q/U by spin-2 harmonic rotation (``map2alm`` with
  healpy's pixel weights at ``lmax = 3 * working_nside - 1``, ``rotate_alm``,
  ``alm2map``), so the polarization basis turns with the frame. The
  polarized and unpolarized PySM3 loads give the same Stokes I.

The rotation is astropy's Galactic-to-ICRS transform (true ICRS), not
healpy's ``coord=["G", "C"]``, whose equatorial frame is FK5 (J2000), 1.5356e-7
rad (31.67 mas, the FK5-to-ICRS frame bias) from ICRS. healvis uses healpy's frame, so its diffuse
visibilities no longer agree with RadioSim's to the last digits.

``working_nside`` defaults to the model's native NSIDE (GSM2008 and Haslam
512, GSM2016 1024, LFSM 256; for PySM3 the largest ``max_nside`` of the
components in PySM3's ``presets.cfg``, 512 for a preset that names none and
up to 8192) and can be set to any power of two. PySM3 computes the emission
at ``working_nside``, which for a high-resolution preset takes time and
memory. The provenance note records the frame and the working NSIDE.

The ``icrs`` route keeps a small interpolation residual. Measured on pygdsm's
150 MHz maps, as the rms of ``(map - reference) / reference`` over all
pixels, where the reference is each ICRS output pixel's area average of the
native map (64 x 64 samples per pixel at NSIDE 32 and 64, 32 x 32 at 128,
16 x 16 at 256, 8 x 8 at 512):

============ ====== =========== ============= ==========================
Model        NSIDE  ``icrs``    before D25    reference sampling (rms)
============ ====== =========== ============= ==========================
Haslam       32     1.3e-4      2.4e-2        1.0e-4
Haslam       64     1.8e-4      1.7e-2        6.8e-5
Haslam       128    2.8e-4      7.5e-3        1.4e-4
Haslam       256    4.3e-4      2.4e-3        2.9e-4
Haslam       512    8.0e-4      8.0e-4        5.4e-4
GSM2008      64     2.1e-4      2.2e-2        7.4e-5
LFSM         64     2.7e-4      5.0e-3        4.5e-5
GSM2016      64     6.3e-4      1.7e-1        2.9e-4
============ ====== =========== ============= ==========================

"Before D25" is the earlier route (average down to ``nside`` first, then
rotate with healpy's matrix). The last column compares the reference with
one built from half as many samples per side, a bound on the reference's own
error, which is of the same order as the ``icrs`` figures. LFSM is
interpolated once already inside pygdsm (equatorial to Galactic), which this
choice cannot undo.

``radiosim.core.sky.convert_healpix_frame(model, "icrs" | "galactic",
working_nside=None)`` performs the same rotation on a loaded full-sky map
(pixel rotation for I and V, spin-2 harmonic rotation for Q/U, Planck
Stokes I in intensity), so a Galactic map can be combined with ICRS
components in Python. Its ``working_nside`` defaults to the map's own NSIDE.
Converting a map that was already averaged down rotates after the average:
a Haslam 150 MHz map loaded with ``output_frame: galactic`` at NSIDE 64 and
then converted differs from the ``icrs`` load by 1.7e-2 rms relative (1.5e-2
with ``working_nside=512``), the error the ``icrs`` route removes. Convert
the native-NSIDE map (512 for Haslam; converted and then averaged to 64 it
equals the ``icrs`` load), or load in the frame you need.

The Q/U rotation integrates with healpy's pixel weights. RadioSim looks the
weight file for the working NSIDE up as healpy does: in the astropy download
cache, then on healpy's data site and its mirror, except under the offline
policy (``execution.offline``), where it reads the cache only and makes no
network attempt. The file for NSIDE 4096 is 101 MB and
the one for NSIDE 8192 is 403 MB; healpy's main data site lacks the NSIDE
8192 file and healpy fetches it from its GitHub mirror. From NSIDE 32 the
file is required: when it is neither cached nor fetchable the load raises
``PixelWeightsUnavailableError`` rather than rotating without weights.
Dropping the weights moves the result, as max|unweighted - weighted| over
max|weighted| (PySM3 3.4.0 ``s1``, 150 MHz, Galactic to ICRS), by 5.1e-3 in Q
and 5.2e-3 in U at working and output NSIDE 64, 1.7e-3 and 1.9e-3 at working
NSIDE 64 with output NSIDE 32, and 3.8e-3 and 4.8e-3 at NSIDE 128. A
polarized ICRS load is therefore the same whatever the cache holds. healpy publishes no weight file below NSIDE 32, and there the rotation
always runs without weights: an exact l = 2 test field then comes back to
3.9e-3 of its peak (NSIDE 16) instead of 4.1e-13. A ``working_nside`` below the output NSIDE is
accepted, with a warning: the map is rotated at that NSIDE and then upgraded
by pixel duplication.

HEALPix maps in different frames cannot be combined, so a document whose
sources fix two frames (a Galactic diffuse source with an ICRS one, an ICRS
``fits_image``, or a ``healpix_map`` test source) is rejected when it is
validated (a ``fits_image`` on the HEALPix route is ICRS unless its
``output_frame`` names another). Point sources are binned into a Galactic map. Under
``visibility.sky_representation: healpix_map``, polarized point sources
cannot be binned into a polarized Galactic PySM3 map; ``radiosim validate``
reports that as ``healpix_frame_polarized_binning``, and ``hybrid`` or
``output_frame: icrs`` avoids it.

Brightness convention
^^^^^^^^^^^^^^^^^^^^^

A HEALPix map in kelvin is converted to surface brightness with its Stokes-I
``brightness_conversion``. The default everywhere -- the ``SkyModel``
container, ``sky_model.brightness_conversion`` in YAML, every loader,
factory and combination entry point -- is ``"rayleigh-jeans"``, because radio
sky maps written in kelvin (GSM2008/2016, LFSM, Haslam, PySM3, 21-cm cubes,
mean-subtracted or interferometric maps, skyh5 files) are Rayleigh-Jeans
brightness temperatures:

.. math::

   T_\mathrm{RJ} = \frac{c^2 I_\nu}{2 k \nu^2},
   \qquad I_\nu = \frac{2 k \nu^2}{c^2} T_\mathrm{RJ}.

The conversion is linear and sign-preserving, so zero and negative pixels are
valid and are converted, never zeroed or clipped.

``k``, ``c`` and ``h`` are the exact SI values (``k = 1.380649e-23`` J/K,
``c = 299792458`` m/s). Other codes use older or rounded ones, so a comparison
in Jy of the same kelvin map has a floor that is not rounding error: healvis
(commit ``9c17ef4``) has ``k = 1.380658e-23`` and gives 6.5e-6 more flux
density, and pygdsm 1.6.4, in its GSM2016 module, has ``k = 1.38065e-23`` and
``c = 2.99792e8`` and gives 3.8e-6 more. Both offsets are the same at every
frequency.

``"planck"`` is an explicit opt-in for maps that really are *thermodynamic*
temperatures. It applies ``B_nu(T) = 2 h nu^3 / c^2 / (e^{h nu / k T} - 1)``,
which is defined only for finite ``T > 0``, so under Planck every Stokes-I
pixel that is converted -- in the HEALPix solver (checked over the whole map
at every simulated channel, before any visibility work), in HEALPix
combination, in HEALPix-to-point conversion and in
``subtract_bright_sources`` -- must be finite and strictly positive;
otherwise a ``ValueError`` names the pixel count and the convention. A map
with blank (0 K) pixels, such as a partial-sky FITS reprojection or a
rasterized point catalog, therefore cannot be simulated under Planck. Do not
select Planck for an RJ map: for ``T`` comparable to ``h nu / k`` (5.76 mK at
120 MHz) it gives a much smaller intensity (a uniform 5 mK sky at 120 MHz
comes out at about 0.53 of its RJ value), and over the CMB-free sky it lowers
flux density by ``x / (e^x - 1)`` with ``x = h nu / k T``.

Stokes Q, U and V follow the model's ``polarization_brightness_conversion``
(default ``rayleigh-jeans``, because polarized brightness can be negative).
Its ``"planck"`` setting reads each Stokes map as the temperature ``T_X`` with
``X_nu = B_nu(T_X) Omega_pix``, the Planck law applied to each Stokes parameter
on its own. ``materialize_healpix_model`` / ``materialize_point_sources_model``
write and read that reading, and the HEALPix solver uses it too; there every
Q/U/V pixel of every simulated channel must be finite and strictly positive,
or the run raises ``ValueError`` before any visibility work. HEALPix
combination refuses polarized maps not labelled ``rayleigh-jeans``. A model with
``coherent_brightness_conversion=True`` is read with Rayleigh-Jeans for Stokes I
and Q/U/V alike, whatever its two labels say, by the conversions and by the
HEALPix solver. The solver's ``output_units="K.sr"`` exists only on the
Stokes-I path; asking for it with polarized maps and ``include_polarization``
raises ``ValueError``.

**Maps in Jy/sr.** ``HealpixData`` also takes a map whose unit is ``"Jy/sr"``
(``i_unit``, ``q_unit``, ``u_unit``, ``v_unit``) and stores kelvin. Such a map is
an intensity, so no law changes the sky it describes: the model holds each
Stokes map as the temperature of the given intensity under the law it declares
(or Rayleigh-Jeans under ``coherent_brightness_conversion``), and re-declaring
the law with ``sky.replace(brightness_conversion=...)`` converts the stored
kelvin with it. ``HealpixData.intensity_maps`` names the maps given this way. A
map given in kelvin is different: its numbers are read with whatever law the
model declares. Planck has no temperature for an intensity that is not strictly
positive, so a ``planck`` model refuses a ``Jy/sr`` map with such a pixel.

**skyh5 files.** pyradiosky defines a skyh5 file's kelvin as Rayleigh-Jeans,
and ``pyradiosky_file``, ``skyh5_multifile`` and ``load_skyh5`` always read
them that way. ``brightness_conversion`` sets only the label a map is *held*
under: ``planck`` holds Stokes I as the Planck temperature of the same
intensity, ``T_P = (h nu / k) / ln(1 + h nu / (k T_RJ))`` (every value a
finite ``T > 0``, else ``ValueError``), and never reinterprets the stored
numbers, so a global ``sky_model.brightness_conversion: planck`` does nothing
wrong to a skyh5 source. ``save_skyh5`` writes a ``planck`` map as the
Rayleigh-Jeans temperature of the same intensity,
``T_RJ = (h nu / k) / (e^{h nu / k T_P} - 1)``, and records the label in the
``radiosim_skyh5_conventions`` attribute; ``load_skyh5`` restores it.

A file whose stored kelvin follow another law says so with
``file_temperature_law`` (a separate input, ``rayleigh_jeans`` when not
written):

- ``thermodynamic``: Stokes I is a Planck temperature (``T > 0``) and is
  converted to the Rayleigh-Jeans temperature of the same intensity, unless
  the map is held as ``planck``, when the stored values are kept. Q, U and V
  stay Rayleigh-Jeans.
- ``k_cmb``: all four Stokes parameters are linearised CMB-anisotropy kelvin
  about ``cmb_temperature_k`` (required; RadioSim assumes no CMB temperature)
  and are multiplied by ``x^2 e^x / (e^x - 1)^2`` with
  ``x = h nu / (k T_0)``. The map is a fluctuation about ``T_0``; the CMB
  monopole is not added. The factor is the one astropy's
  ``thermodynamic_temperature`` equivalency gives (to a relative 1e-15 at
  150 MHz). The ``pysm3`` loader has no such option: it converts PySM3's
  emission to ``K_RJ`` itself before RadioSim reads it.

A law other than ``rayleigh_jeans`` is refused on a file RadioSim wrote (its
kelvin are already Rayleigh-Jeans, so it would convert twice), on a ``Jy/sr``
file and on a point-source file.

When ``regrid_healpix_model`` changes NSIDE, Planck-labelled Stokes I is
regridded in physical intensity space at each channel frequency, then
converted back to Planck temperature. The old and new pixel areas are
accounted for, so the integrated intensity is conserved within the configured
storage precision. Averaging Planck temperatures directly would change the
intensity of a nonuniform sky. Source Planck pixels must be finite and
strictly positive; conversion-domain checks are not bypassed by regridding.
Regenerate Planck maps downsampled by older versions from their original
inputs, along with simulations that used them.

Rayleigh-Jeans regridding keeps the existing direct temperature operation,
including signed and zero pixels. Regridding preserves the coordinate frame,
frequency grid, RING/NEST ordering and storage precision, and keeps the
existing restrictions on changing payloads with attached native evidence.
Stokes V is resampled like a Rayleigh-Jeans Stokes-I map. Q and U are a
spin-2 field and are resampled together: each value is parallel-transported
along the great circle into the North/East basis of the pixel it is averaged
into (downgrade) or copied to (upgrade), then averaged or copied as
``healpy.ud_grade`` does for a scalar. Resampling Q and U as two scalars
ignores that the basis turns across a pixel. On the smooth test field of
the changelog (l up to 24, NumPy seed 1) downgraded from NSIDE 64 to 32, that
left an error of 7.7e-2 of the peak polarized intensity within 15 degrees of
the poles, against 1.7e-3 with the transport, measured against healpy's
spin-2 harmonic synthesis; the values depend on the field.

Alias forms resolve through the loader registry. For example,
``kind: gsm2008`` becomes ``diffuse_sky`` with ``model: gsm2008``,
and explicit fields still win:

.. code-block:: yaml

   sky_model:
     sources:
       - kind: gsm2016
         options:
           nside: 128
           output_frame: icrs
       - kind: gsm2016
         options:
           model: haslam
           nside: 64
           output_frame: icrs
           haslam_spectral_index: -2.6
           cmb_brightness: rayleigh_jeans

HEALPix NSIDE
^^^^^^^^^^^^^

A run that solves on a HEALPix grid (``visibility.sky_representation:
healpix_map``) or carries a HEALPix component (``hybrid``) uses exactly one
NSIDE, chosen by one rule (:mod:`radiosim.core.healpix_nside`). RadioSim never
picks between different NSIDEs or regrids a loaded map on its own.

1. **A requested NSIDE is honoured exactly.** A request is an ``nside`` the
   document writes: ``sky_model.sources[i].nside`` for a built-in kind
   (``diffuse_sky``, ``pysm3``, ``fits_image``, ``test_sources``,
   ``realistic_foreground``), or ``sky_model.sources[i].options.nside`` for a
   registered alias (``gsm2008``, ``haslam``, ``poisson_confusion``, ...).
   A loader with an ``nside`` option loads at the request. Two different
   requests are a conflict, and under ``healpix_map`` a loaded map at another
   NSIDE is a conflict.
2. **Without a request, the inputs' own NSIDE is used, unchanged.** A
   ``pyradiosky_file`` or ``skyh5_multifile`` map has no ``nside`` option and
   keeps its file's NSIDE. A source whose ``nside`` is not written loads at
   that option's default: 32 for ``kind: gsm2008`` and the other diffuse
   aliases (the ``load_diffuse_sky`` default), 64 for ``diffuse_sky`` and
   ``pysm3``, 128 for ``realistic_foreground``. ``fits_image`` on the HEALPix
   route has no default: its ``nside`` is required. A default is not a
   request.
3. **HEALPix inputs at different NSIDEs are a conflict.** This is the same
   convention ``prepare_sky_model`` applies to its inputs (the first HEALPix
   input fixes the grid; a different NSIDE is refused). The run raises
   ``HealpixNsideConflictError`` naming every input's NSIDE and the key that
   changes it: set the ``nside`` of every source that has one to a common
   value, or, for files at different NSIDEs, regrid the files beforehand
   (``regrid_healpix_model``).
4. **A sky with no HEALPix input** is materialized, where a grid is needed
   (``healpix_map`` with ``allow_lossy_point_rasterization``), at NSIDE 64
   unless an ``nside`` on a source (for example ``test_sources``) requests
   another.

``point_sources`` runs never conflict. ``radiosim validate`` reports every
conflict the document alone determines -- two different requests, or option
defaults that disagree -- as ``healpix_nside_conflict``; a conflict that
depends on a file's own NSIDE is reported at setup, before any visibility work.

.. code-block:: yaml

   sky_model:
     sources:
       - kind: pyradiosky_file     # an NSIDE-16 skyh5 map
         filename: diffuse_n16.skyh5
       - kind: gsm2008             # loads at 32 by default: a conflict ...
         options:
           nside: 16               # ... resolved by matching the file
           output_frame: icrs

Combined Models
^^^^^^^^^^^^^^^

Combine diffuse and point source emission:

.. code-block:: python

   from radiosim.core.sky import prepare_sky_model
   from radiosim.core.sky.loaders import load_diffuse_sky, load_gleam
   from radiosim.core.precision import PrecisionConfig
   import numpy as np

   precision = PrecisionConfig.double()
   frequencies = np.linspace(100e6, 200e6, 11)

   gleam = load_gleam(
       flux_limit=1.0, max_rows=10000, precision=precision,
       vizier_host="vizier.cfa.harvard.edu",
       flux_quantity="peak", spectral_index="catalogue",
       position_frame="icrs",
       missing_spectral_index=-0.8,
   )
   gsm = load_diffuse_sky(
       model="gsm2008",
       frequencies=frequencies,
       nside=64,
       output_frame="icrs",
       precision=precision,
   )
   combined = prepare_sky_model(
       [gleam, gsm],
       representation="healpix_map",
       nside=64,
       frequencies=frequencies,
       mixed_model_policy="warn",
       brightness_conversion="rayleigh-jeans",
       precision=precision,
   )

Both inputs carry the default ``rayleigh-jeans`` label, so the explicit
target only restates it. Inputs with different ``brightness_conversion``
labels need an explicit target; without one ``prepare_sky_model`` raises
rather than pick a convention silently.

The target names the label of the **combined output**; it never relabels an
input. Each HEALPix input's Stokes-I map is read in its own
``brightness_conversion`` (the label its loader or ``sky_model.sources[]``
entry gave it -- polarized ``pysm3`` maps are always ``rayleigh-jeans``) and
converted to
intensity, point sources add their flux density, and the summed intensity is
converted once into the target label. So a Rayleigh-Jeans map combined under
``brightness_conversion: planck`` keeps its intensity and is stored as the
Planck temperature of that intensity, and a hybrid run gives
``V_hybrid = V_point + V_healpix``. When every HEALPix input and the target
are ``rayleigh-jeans`` the kelvins are added directly, which is exact. A
``planck``-labelled input must have every Stokes-I pixel finite and ``T > 0``
under either target, and a ``planck`` target rejects a negative summed
intensity (for example a mean-subtracted RJ map); both raise ``ValueError``
rather than clip. Stokes Q/U/V maps are K_RJ by convention under either label
and are added with the linear Rayleigh-Jeans factor. Combined into a
``healpix_map``, a hybrid input contributes both its map and its point
sources, binned with the same nearest-pixel rule as
``materialize_healpix_model``. Declared ``monopole_k`` values (each the mean
of the input's first channel, in its own label) are merged the same way:
each is converted to intensity at the first channel of the combined grid, the
intensities are added, and the sum is read back in the target label. Planck
temperatures do not add (Planck 50 mK + 30 mK is 0.0766 K at 150 MHz, not
0.08 K). When a value cannot be merged, the measured monopole of a full-sky
result stands in. A single input is returned unchanged with its own label,
except a hybrid asked for as a ``healpix_map``, whose point sources are binned
into its own map by the same rule.

Before anything is added, ``prepare_sky_model`` checks that no source is
counted twice. Each input contributes a diffuse layer (its HEALPix map) and a
point layer (its point sources); a hybrid contributes both. Every pair of
layers from two different inputs is checked. Footprints decide first: two
inputs whose ``coverage_footprint`` values share no pixel (compared on the
coarser of their two grids) share no sky and pass. A full-sky input meets
every other input; an input with no footprint is treated as overlapping. For
inputs that share sky, or may:

- **map + catalogue** passes when the map is fully source-subtracted
  (``source_subtraction: all``), or subtracted above a threshold that the
  catalogue picks up exactly. Under ``gate_mode: reference`` the threshold,
  scaled with the power law ``subtraction_scaling_alpha`` (default -0.7) to the
  catalogue's ``flux_completeness_freq_hz``, must equal the catalogue's floor
  (``flux_completeness_jy[0]``, to a relative 1e-12): a higher floor loses the
  sources in between, a lower one counts them twice. Under
  ``gate_mode: per_channel`` the catalogue is cut to each channel (above), so
  it must start at or below the lowest scaled threshold and reach the highest.
- **catalogue + catalogue** passes when the two completeness bands, scaled to
  one frequency with the same power law, do not overlap (a confusion layer
  that ends where a bright catalogue starts). Otherwise a source can be in
  both.
- **map + map** always passes this check. Provenance does not say which
  emission a map holds, so two components (synchrotron and dust) cannot be
  told from two surveys of the same emission; keeping them apart is up to
  you.

A map's angular resolution plays no part: a map with no source subtraction
holds the sources whatever its resolution. ``flux_completeness_jy`` must be
ordered (``0 <= S_min <= S_max``, ``S_max`` may be ``inf``) and
``angular_resolution_rad`` too (``0 <= theta_min <= theta_max``). A combined
model's angular range is the union of its inputs' ranges.

Every input with a HEALPix map must declare its ``monopole_convention``; a
catalogue without a map need not, since its sources add their own flux. Use
``no_monopole`` for a component with no sky-average level of its own, such as
CMB anisotropy: it combines with every convention, while a
``mean_subtracted`` map (whose level was removed) is refused beside an
absolute one under every policy. Two inputs that each declare
``absolute_with_cmb`` are refused under every policy, and with
``assume_disjoint``, when their footprints overlap or are not known: their sum
would count the CMB twice there. Patches with disjoint footprints carry it
once per pixel and combine, a union that covers the whole sky included. Keep
the CMB in one input otherwise, for example by loading the others with
``include_cmb=False``.

``SkyProvenance.cmb_brightness`` (``rayleigh_jeans``, ``thermodynamic`` or
``linearized``)
states how the CMB an input carries is written into its map. When two or more
inputs carry CMB (``absolute_with_cmb`` or a declared ``cmb_brightness``),
different forms are refused under every policy, and an input that declares
none is refused under ``error``, warned about under ``warn`` and let through
under ``allow``. A single CMB carrier needs no form.

If disjointness was verified out of band, pass ``assume_disjoint=True`` (or
``sky_model.assume_disjoint: true`` in YAML) to skip only the
double-counting rules while keeping the monopole and CMB checks. Set
``mixed_model_policy="warn"`` or ``"allow"`` only when you need the broader
override that also relaxes the escalation of an undeclared monopole
convention or CMB form.

Realistic Foreground Recipe
^^^^^^^^^^^^^^^^^^^^^^^^^^^

``realistic_foreground_sky`` (``kind: realistic_foreground``) composes a
source-subtracted diffuse template with one bright point catalogue, cut where
the template's own source subtraction starts, so ``prepare_sky_model`` can
check they are disjoint. Its defaults build the whole sky from the ``haslam``
template and ``gleam`` (GLEAM EGC), at NSIDE 128.

.. code-block:: python

   import numpy as np
   from radiosim.core.precision import PrecisionConfig
   from radiosim.core.sky import realistic_foreground_sky

   sky = realistic_foreground_sky(
       frequencies=np.array([150e6]),
       precision=PrecisionConfig.double(),
       diffuse_kwargs={
           "output_frame": "icrs",
           "haslam_spectral_index": -2.6,
           "cmb_brightness": "rayleigh_jeans",
       },
       bright_catalog_kwargs={
           "vizier_host": "vizier.cfa.harvard.edu",
           "flux_quantity": "peak",
           "position_frame": "icrs",
           "spectral_index": "catalogue",
           "missing_spectral_index": -0.8,
       },
       bright_catalog_flux_min_jy=1.0,
       bright_catalog_spectral_index_range=(-2.5, 0.9),
   )

.. code-block:: yaml

   sky_model:
     sources:
       - kind: realistic_foreground
         diffuse_kwargs:
           output_frame: icrs
           haslam_spectral_index: -2.6
           cmb_brightness: rayleigh_jeans
         bright_catalog_kwargs:
           vizier_host: vizier.cfa.harvard.edu
           flux_quantity: peak
           position_frame: icrs
           spectral_index: catalogue
           missing_spectral_index: -0.8
         bright_catalog_flux_min_jy: 1.0
         bright_catalog_spectral_index_range: [-2.5, 0.9]

The recipe does not choose the diffuse map's frame: ``diffuse_kwargs`` must
name ``output_frame`` (see "Output frame" above), and the bright catalogue
and the confusion layer are binned into that frame.

The default bright catalogue, ``gleam``, is a VizieR catalogue, so the
recipe needs ``bright_catalog_kwargs: {vizier_host: ...}`` (see "Which VizieR
server answers" above); a missing host is refused before any request.

The VizieR loaders refuse a load with no ``region``, no ``max_rows`` and no
``allow_full_catalog: true``, so that a whole catalogue is never downloaded by
accident. Without a ``region`` the recipe passes ``allow_full_catalog=True``
itself, because its flux floor bounds the download (13,283 GLEAM EGC rows at
1 Jy, 2,080 at 3 Jy) and logs it at ``INFO``. An ``allow_full_catalog``, ``max_rows`` or ``region`` in
``bright_catalog_kwargs`` replaces that choice:
``bright_catalog_kwargs: {allow_full_catalog: false}`` restores the refusal,
and ``{max_rows: N}`` loads the first ``N`` rows VizieR serves (table order,
not the brightest). A ``region`` restricts the diffuse and catalogue layers
alike. The combined sky's coverage is then the region (``PARTIAL_SKY`` with
the region's footprint) when ``bright_catalog_kwargs`` and ``diffuse_kwargs``
give no other ``region`` (one built from the same numbers counts as the same:
a circle, range or rectangle of the same kind and numbers, a union only as the
same object) and
the diffuse loader declares full-sky coverage or a footprint that contains the
region's. Otherwise it is the union of the layers' footprints (each
catalogue's packaged survey footprint cut to the region it was loaded in), or
``UNKNOWN`` for a catalogue without a packaged survey footprint (``3c``) and
for a ``provenance`` in ``diffuse_kwargs`` that declares no coverage. A
``region`` in ``bright_catalog_kwargs`` or ``diffuse_kwargs`` replaces the
recipe's ``region`` for that layer, and that layer's coverage is cut to the
region it was loaded in, not to the recipe's. Given only in
``bright_catalog_kwargs``, it restricts the catalogue alone: the diffuse layer
still covers the whole sky, without bright sources outside the region, and the
result says ``FULL_SKY``. A ``region`` that holds every pixel of the coverage
grid (``SkyRegion.coordinate_range(0, 360, -90, 90)``, a circle of radius 180
deg) gives ``FULL_SKY`` coverage. RACS, which is fetched through CASDA TAP with its own
``max_rows`` default, has no such guard and is called as before.

**Where the layers meet.** ``haslam`` lacks every source of 2 Jy or more at
408 MHz. The recipe evaluates each catalogue source at 408 MHz with its own
spectrum and keeps it if it reaches 2 Jy there; the map still holds the others.
A source loaded from the catalogue is therefore in one layer only. The same
holds for any template subtracted with ``gate_mode="reference"``, at its own
threshold and frequency. The cut is as good as the catalogue's spectra at that
frequency: GLEAM's ``alpha`` is fitted inside its own 72 to 231 MHz band and
extrapolated to 408 MHz. For one subtracted with ``gate_mode="per_channel"``
the combine makes the cut in each channel instead. A catalogue whose spectra
are sampled and lack the template's threshold frequency cannot be cut and is
refused.

``bright_catalog_flux_min_jy`` is how deep the catalogue is loaded, at its own
frequency. It has to reach every source the map lacks, and how faint such a
source can be depends on its spectral index: 2 Jy at 408 MHz is 3.29 Jy at
GLEAM's 200 MHz for an index of -0.7, 2 Jy for 0 and 1.05 Jy for +0.9. State
the lowest and the highest index to allow for in
``bright_catalog_spectral_index_range``; it is required beside a template
subtracted above a threshold, has no default, and is refused beside one with
``source_subtraction: all``. A floor too high for that range raises
``ValueError`` naming the highest floor that works; a lower floor only loads
more rows. For a catalogue below the template's frequency the highest index
decides, for one above it (``nvss``, ``racs``) the lowest. The range sets the
floor and nothing else: it changes no spectrum and drops no source.

No finite floor holds every spectrum. A source the map lacks whose index is
outside the range can be fainter than the floor, and is then in neither layer.
When sources that were loaded have such spectra, a ``UserWarning`` gives their
number and the floor that would hold the most extreme of them. Counted on the
13,283 GLEAM EGC rows at or above 1 Jy (``Fpwide``, with ``alpha`` or -0.8
where blank), of which 1,724 reach 2 Jy at 408 MHz:

.. list-table::
   :header-rows: 1
   :widths: 22 22 18 18 20

   * - Floor at 200 MHz (Jy)
     - Highest index held
     - In both layers
     - In neither layer
     - Rows loaded
   * - 1.0
     - +0.97
     - 0
     - 0
     - 13,283
   * - 2.0
     - 0.00
     - 0
     - 44
     - 4,354
   * - 3.2944
     - -0.70
     - 0
     - 200
     - 1,749

Rows fainter than 1 Jy were not in that sample, so it cannot show what a 1 Jy
floor leaves out; the highest index in it is +2.01, which needs a floor of
0.478 Jy. Before this rule the catalogue started at 3.2944 Jy and was not cut,
which left the same 200 sources in neither layer and put 225 in both.

With a VizieR or RACS catalogue and a pygdsm template a floor is refused before
anything is downloaded when it is too high at every frequency the catalogue's
flux limit can be at. That is one frequency for every catalogue but WENSS,
whose loaded rows decide between its parts' 325 and 352 MHz, so a floor that
fits only one of them can be refused after the download. A confusion band that
does not end at the floor and a dN/dS preset of another frequency are refused
before any download too. A ``flux_limit`` (or ``flux_min``) in
``bright_catalog_kwargs`` overrides the floor sent to the catalogue, and that
floor is checked too, before any download, in two ways:

- **Against the diffuse threshold**, for a catalogue that needs the network,
  under the default ``mixed_model_policy`` (``error``). The combination would
  refuse such a catalogue after the download under ``error`` only. It warns
  under ``warn`` and passes under ``allow``. A local catalogue such as
  ``test_sources`` is loaded first and checked by the combination's own rule.
- **Against the confusion band**, for any catalogue. A band that stops below
  the floor sent leaves a gap, and one that reaches above it counts the
  sources between twice. This raises under ``error``, warns (``UserWarning``,
  naming the gap or the overlap) under ``warn``, and passes silently under
  ``allow``. The combination never compares the catalogue with the confusion
  layer, so this rule is the recipe's own. At ``bright_catalog_flux_min_jy``
  itself it raises under every policy.

A floor that is not a finite number is refused before any download.

Other refusals that need no data also come before any download: an unknown
GLEAM ``catalog``, MALS or LoTSS ``release`` or RACS ``band`` in
``bright_catalog_kwargs``, and a ``provenance`` in ``diffuse_kwargs`` whose
``monopole_convention`` the combination refuses (``mean_subtracted``, beside
the catalogue's ``absolute_no_cmb``, under every ``mixed_model_policy``;
``unknown`` under the default ``error``).

``nvss``, ``sumss``, ``tgss`` and ``vlass`` list Gaussian shapes, which the
recipe's HEALPix output cannot hold. A whole-sky load with a floor at or below
the flux the loader gives the table's brightest row of nonzero width (858.423,
105.805, 9228.06 and 10.054172000000001 Jy, read on 2026-12-02) is refused
before the download, and any other load of them is refused after it if it
holds such a row.
``test_sources`` applies the recipe's floor only when ``flux_max`` is given too.

Test Sources
^^^^^^^^^^^^

Simple point sources for testing:

.. code-block:: python

   from radiosim.core.sky import create_test_sources
   from radiosim.core.precision import PrecisionConfig

   precision = PrecisionConfig.double()
   sky = create_test_sources(
       num_sources=100,
       flux_range=(2.0, 8.0),
       dec_deg=-30.0,
       spectral_index=-0.8,
       reference_frequency=150e6,  # Hz, where flux_range is defined
       precision=precision,
   )

Every source has the spectrum
``S(nu) = S (nu / reference_frequency) ** spectral_index``. The default
``spectral_index`` is 0 (flat), which needs no reference frequency; a nonzero
one without a reference frequency is an error, because no observing channel is
ever used in its place. The point and HEALPix representations have the same
spectrum; a point sky has it under either simulator (``mmode`` takes no HEALPix
sky). In a configuration the field is
``reference_frequency_hz``.

``polarization_fraction`` (linear, 0 to 1) and ``stokes_v_fraction`` (-1 to 1,
signed as Stokes V is) apply to every source. The sum of their squares cannot
exceed 1.

The default ``distribution="uniform"`` is deterministic: a ring of
``num_sources`` sources at ``dec_deg``, right ascensions ``360 i / n`` deg,
fluxes evenly spaced over ``flux_range``. ``distribution="random"`` draws
positions **uniform on the sphere** inside the declination band
``[max(-90, dec_deg - dec_range_deg), min(90, dec_deg + dec_range_deg)]``
(``dec_range_deg`` defaults to 10): right ascension uniform on ``[0, 360)``
deg, ``sin(dec)`` uniform between the sines of the band edges (so the density
per degree of declination is proportional to ``cos(dec)``, not flat), and flux
uniform on ``flux_range`` (``flux_min`` and ``flux_max`` in a configuration,
given together or not at all). A band that touches a pole keeps its resolution
however narrow it is. The three are drawn in that order from
``numpy.random.default_rng(seed)``; a fixed ``seed`` reproduces the sky, and
the seed used is recorded in ``provenance.rng_seed``.

Configuration:

.. code-block:: yaml

   sky_model:
     flux_unit: "Jy"
     sources:
       - kind: test_sources
         num_sources: 100
       - kind: test_sources          # uniform on the sphere, -40 to -20 deg
         num_sources: 100
         distribution: random
         seed: 42
         dec_deg: -30.0
         dec_range_deg: 10.0
         flux_min: 0.5               # with flux_max, in sky_model.flux_unit
         flux_max: 5.0
         spectral_index: -0.7
         reference_frequency_hz: 150.0e+6

``flux_min`` and ``flux_max`` are in ``sky_model.flux_unit`` and are given
together or not at all; with neither, fluxes span 1 to 10 Jy. ``flux_max``
must be at least ``flux_min``.

**Unseeded draws.** ``test_sources`` with ``distribution: random``,
``poisson_confusion``, ``extragalactic_point_sources`` and
``realistic_foreground`` with a ``confusion_flux_range_jy`` draw random
numbers. A configuration that leaves such a source without a ``seed`` must say
what that means in ``sky_model.unseeded_random_sources``: ``refuse`` (or
leaving the key out) refuses the document, so every draw is seeded;
``draw_and_record`` draws a seed from OS entropy at setup and writes it into
the result's resolved configuration as that source's ``options.seed``, so a
rerun with that seed reproduces the cube bit for bit. The recorded seed enters
``provenance_sha256``, not ``scientific_sha256``, which hashes the cube itself.

The flux options of a loader nested in a source's options
(``bright_catalog_kwargs``, ``diffuse_kwargs``: ``flux_limit``, ``flux_min``,
``flux_max``) are in ``sky_model.flux_unit`` too, like the same names at the
top level of a source. Options whose names end in ``_jy`` are in Jy.

The default provenance declares full-sky coverage whatever the declination
band: the sources are the whole synthetic sky, and nothing exists outside the
band. Set ``provenance_override`` to declare otherwise.

Extragalactic Point Sources (Mittal et al. 2024)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A statistical extragalactic foreground population following Mittal,
Kulkarni, Anstey & de Lera Acedo 2024 (MNRAS 534, 1317; the model behind
the ``epspy`` package — cite that paper when you use this loader): source
counts drawn from a validated ``dN/dS`` preset (Gervasi et al. 2008 by
default; Mandal et al. 2021 and Intema et al. 2017 also ship), unclipped
Gaussian spectral indices (default ``(-0.681, 0.5)``, the paper's
``beta ~ N(2.681, 0.5)`` in RadioSim's ``S ∝ nu^alpha`` convention via
``alpha = 2 - beta``), and by default angular clustering from the paper's
power-law 2PACF (Rana & Bagla 2019: ``A=7.8e-3``, ``gamma=0.821``; pass
``clustering_amp=0`` for an isotropic sky):

.. code-block:: python

   import numpy as np
   from radiosim.core.sky import load_extragalactic_point_sources
   from radiosim.core.precision import PrecisionConfig

   precision = PrecisionConfig.double()

   # Discrete sources for the point-source RIME (exact positions).
   sky = load_extragalactic_point_sources(
       flux_range_jy=(1e-2, 1e-1),
       seed=42,
       precision=precision,
   )

   # Deep populations stream directly into HEALPix brightness maps in
   # bounded memory (no per-source arrays, no max_sources ceiling).
   maps = load_extragalactic_point_sources(
       flux_range_jy=(1e-6, 1e-1),
       representation="healpix_map",
       nside=128,
       frequencies=1e6 * np.arange(50, 201),
       seed=42,
       precision=precision,
   )

Configuration (aliases ``eps`` and ``mittal2024`` also work):

.. code-block:: yaml

   sky_model:
     flux_unit: "Jy"
     sources:
       - kind: extragalactic_point_sources
         options:
           flux_range_jy: [0.01, 0.1]
           clustering_amp: 0.0078
           seed: 42

The realization is reproducible from the seed recorded in the model's
provenance. ``extragalactic_point_sources`` and ``poisson_confusion`` draw each
population from its own stream, set by the seed, the loader, ``dn_ds`` and
``flux_range_jy``. Several bands or loaders can therefore share one seed and
stay independent, and adding one leaves the others as they were. The region is
not part of the stream: give the same band in two regions two seeds.

``poisson_confusion`` draws its spectral indices from a normal distribution
held to [-2.5, 0.5]. When a drawn index falls outside, the load needs
``spectral_index_bounds``: ``clip`` moves it to the nearer bound, which piles
sources up there, and ``truncate`` draws it again, which gives a truncated
normal. With the default (-0.8, 0.2) none is expected to fall outside.

Note one deliberate difference from the ``epspy`` reference
implementation: fluxes are sampled from the stated ``dN/dS`` with the
correct integration measure, whereas ``epspy``'s log-grid draw omits the
``dS`` cell widths and therefore realizes a fainter ``dN/dS · S⁻¹``
distribution. The paper's fiducial range is 1 µJy to 100 Jy, for which its
Table 3 gives a mean sky temperature of 1.234 K at 150 MHz; the stated counts
integrate to 37.6 K over that range, and to 1.27 K with the ``S⁻¹`` weighting.
The ``maps`` example above stops at 0.1 Jy, where the counts integrate to
17.0 K. Expect this loader to produce the brighter, count-consistent sky; see
``radiosim/core/sky/loaders/extragalactic.py`` for the full deviation
list.

**Region-limited draws.** With a ``region`` (any shape or a union), the
expected source count is ``λ = counts_per_sr × region.area_sr()`` in every
mode and representation, the value the loader logs and records in the
provenance notes, and every source lies inside the region, however small the
region is relative to ``nside``. The isotropic point form draws
``N ~ Poisson(λ)`` and samples positions uniformly in the region. The
clustered point form and the ``healpix_map`` form draw per-pixel counts on
every pixel that *intersects* the region
(``SkyRegion.healpix_cover``, not the centre-inside ``healpix_mask``), place
each source uniformly inside its pixel at 1/256 of the pixel scale, and
reject those outside the region, so a boundary pixel contributes only its
in-region share and a circle smaller than a pixel still receives its expected
sources. The 1/256 child granularity biases ``λ`` by at most about
``perimeter × (pixel scale / 256) / area`` (below 0.15% for the sub-degree to
few-degree regions tested at ``nside`` 32-128). A region-limited
``healpix_map`` is a sparse map on those cover pixels, so it can include
boundary pixels whose centre lies just outside the region; each holds only
the flux of in-region sources. Cropping it again with
``SkyModel.filter_region`` keeps only centre-inside pixels and drops that
boundary flux.

``region.area_sr()`` is the exact solid angle for every region shape:
closed forms for a circle, a coordinate range and a rectangle, and for a union
the exact union solid angle, independent of any pixelization (disjoint
members sum, two overlapping circles subtract their closed-form lens, and any
other overlap is integrated exactly in ``sin(dec)`` between the declinations
where member boundaries meet). So the logged ``λ``, the ``max_sources`` guard and the
isotropic draw use the same area that the clustered and HEALPix draws
realize, for unions of sub-degree members too.

Custom Point Sources
--------------------

Define custom point sources programmatically using ``create_from_arrays()``:

.. code-block:: python

   import numpy as np
   from radiosim.core.sky import create_from_arrays
   from radiosim.core.precision import PrecisionConfig

   precision = PrecisionConfig.double()
   sky = create_from_arrays(
       ra_rad=np.deg2rad([0.0, 15.0]),
       dec_rad=np.deg2rad([-30.0, -30.0]),
       flux=np.array([10.0, 5.0]),
       spectral_index=np.array([-0.7, -0.8]),
       reference_frequency=150e6,  # Hz, where flux is defined
       precision=precision,
   )

RadioSim keeps custom catalogs in columnar arrays rather than per-source
dictionaries, so ``create_from_arrays()`` is the direct construction API.

``compute_linear_polarization(sky, frequency=...)`` evaluates point sources at
that frequency, spectrum and Faraday rotation included; without a frequency it
returns their reference columns. A model that holds sources and a map needs
``payload="point"`` or ``payload="healpix"``.

``sky.check()`` looks for values that no simulation can use and lists every
problem in one ``ValueError``: positions that are not directions in radians (a
declination beyond a pole, a right ascension outside ``[-2 pi, 2 pi]``),
non-finite fluxes, Stokes Q/U/V, spectral terms or rotation measures, and map
pixels that are not finite or hold ``healpy.UNSEEN``. A source whose polarized
flux exceeds ``|I|`` gives a ``UserWarning`` and passes. ``check()`` is a call
you make; ``Simulator`` does not make it for you.

Reference frequencies and rotation measures are stored as float64 under every
precision preset. The ``single`` and ``mixed`` presets shorten fluxes, spectral
indices and maps only; the direct-sum solver still evaluates a closed-form
spectrum in the preset's ``default`` precision.

An omitted ``spectral_index`` is 0 (flat). Every source with a nonzero
spectral index or spectral coefficient, or with a nonzero rotation measure and
a nonzero Stokes Q or U, needs a positive reference frequency, from ``ref_freq`` (Hz, one per source) or
``reference_frequency`` (Hz, for every source when ``ref_freq`` is omitted).
A missing one is an error, whichever way the source was built: the check is in
``PointSourceData``, so it also covers files that state a slope and no
reference frequency. A rotation measure on a source whose Q and U are 0 at
every frequency rotates nothing, so that source needs no reference frequency
and keeps its rotation measure as stored (decision D09 item 1).

Polarized Sources
^^^^^^^^^^^^^^^^^

Include polarization (Stokes I, Q, U, V):

.. code-block:: python

   sky = create_from_arrays(
       ra_rad=np.deg2rad([0.0]),
       dec_rad=np.deg2rad([-30.0]),
       flux=np.array([10.0]),
       spectral_index=np.array([-0.7]),
       reference_frequency=150e6,
       stokes_q=np.array([1.0]),
       stokes_u=np.array([0.5]),
       stokes_v=np.array([0.0]),
       precision=precision,
   )

A source's ``rotation_measure`` is its **intrinsic**, source-frame Faraday
rotation and is applied here, to the source's own ``(Q, U)``; the *ionospheric*
rotation measure along the line of sight belongs to the ``jones.Z`` term
(:doc:`jones_terms`), is configured separately, and composes with this one
rather than duplicating it.

Sampled spectra without Q/U or V
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A ``PointSpectrum`` (per-channel table) gives each Stokes parameter it carries
at every channel. When it has no Q and U (or no V) and the source's reference
Q, U (or V) is nonzero, those values are defined at no other frequency, so the
source must state how they follow the table (decision D24):

- ``PointSpectrum(..., polarization_from_reference="fractional")``: Q, U and V
  keep the reference polarized fraction, ``X(nu) = X_ref * I(nu) / I_ref``,
  where ``I_ref`` is the table's Stokes I at the channel within 1 Hz of the
  source's reference frequency, and the rotation measure turns Q and U by
  ``RM (lambda^2 - lambda_ref^2)``. The source is refused when no channel
  matches its reference frequency, when its scalar ``flux`` disagrees with the
  table there, or when the reference frequency or ``I_ref`` is not positive.
- ``PointSpectrum.from_polarization_fractions(flux, frequencies, fraction_q=,
  fraction_u=, fraction_v=, rotation_measure=, reference_wavelength_m=)``
  builds explicit Q/U/V tables instead (fractions at the stated reference
  wavelength, rotated by the rotation measure), which are then read as an
  ordinary table.

There is no default and no value that keeps Q, U and V fixed in Jy. The
statement is refused where nothing depends on it (the table carries the
missing columns, or every reference value they would follow is zero). A table
that carries Q and U holds them as observed, so a nonzero rotation measure on
a source whose table Q or U is nonzero is refused. Every consumer (the rime
solver, HEALPix materialization and combination, the catalogue cut, the
pyradiosky export) applies the same rule; the export writes the explicit
tables.

Piecewise power-law spectra
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Any point source can carry a piecewise power-law Stokes I spectrum
(decision D29, addenda 3 to 5) in ``PointSourceData.piecewise``, a
``PointPiecewiseSpectrum``: ordered break frequencies ``b_1 < ... < b_K`` and
one spectral index per segment. With the reference flux ``S_ref`` at the
reference frequency ``nu_ref``:

.. math::

   S(\nu) = S_{\rm ref} \prod_{k=0}^{K} \left(
   \frac{\mathrm{clip}(\nu, b_k, b_{k+1})}{\mathrm{clip}(\nu_{\rm ref}, b_k, b_{k+1})}
   \right)^{\alpha_k}, \qquad b_0 = 0,\ b_{K+1} = \infty.

The flux is continuous at every break, a reference frequency may lie on a
break (its flux is the shared value of both segments), and inside the
reference segment the form is the single power law. The source's
``spectral_index`` must equal the index of the segment that holds its
reference frequency (on a break, the segment above). By default Q, U and V
follow the same scaling, so the polarized fraction and angle are constant, and
the rotation measure then turns Q and U from the reference wavelength, as for a
single power law.

.. code-block:: python

   from radiosim.core.sky import PointPiecewiseSpectrum

   piecewise = PointPiecewiseSpectrum.from_rows(
       [[100e6, 300e6]],            # breaks (Hz), per source
       [[-0.5, -0.8, -1.2]],        # one index per segment
       lower_bound_hz=[50e6],       # optional; NaN = no bound
       upper_bound_hz=[1e9],
   )

Optional validity bounds (allowed on any source) make a frequency below the
lower or above the upper bound an error; nothing is extrapolated past a bound.
Breaks lie strictly inside the bounds, so the outer segments extend to them.

Independent polarization tables
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``PointSourceData.polarization_table`` (a ``PointPolarizationTable``) gives a
source Q, U and V that do not follow Stokes I: a table of frequency, Q, U, V
(at least two rows, strictly increasing frequencies), interpolated linearly in
frequency between rows, ``X = (1 - t) X_k + t X_{k+1}``. A frequency outside
the table is an error. The table needs a declaration with no default:
``"intrinsic"`` (the rotation measure turns Q and U by ``RM * lambda^2``, the
full rotation from zero wavelength) or ``"rotated"`` (already as observed:
passed through, whatever rotation measure the source carries). Its reference
Q, U and V must be zero; Stokes I keeps its own spectrum.

Two interpolation rules apply to different objects and are deliberately
different: a sampled ``PointSpectrum`` is read at the channel that matches the
requested frequency and is never interpolated inside the evaluator (resampling
is a separate operation), while a polarization table attached to an analytic
Stokes I is interpolated linearly. Linear interpolation of Q and U between rows
does not follow Faraday rotation between them: an already-rotated table of a
source with a large rotation measure needs rows dense enough for the angle to
change little between neighbours.

The piecewise spectrum, bounds and polarization table are evaluated by the one
evaluator that the rime solver and every host consumer use (the solver
evaluates them once per run on the simulated channels), and
``execution.simulator: mmode`` evaluates them with it at every channel too, so
the two solvers see the same Stokes values.

Native storage of the full point spectrum
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``save_skyh5`` writes a point payload that carries a piecewise spectrum,
validity bounds or a polarization table in full, and ``load_skyh5`` restores
it. The pyradiosky tables hold each source's reference Stokes values and the
index of its reference segment; the HDF5 group ``radiosim_point_spectrum``
holds the rest:

========================== ====================== ===================================
Dataset                    Shape, type            Meaning
========================== ====================== ===================================
(attribute) ``schema``     string                 ``radiosim.point-spectrum.v1``
(attribute) ``n_sources``  integer                rows, in the file's source order
``rotation_measure``       ``(N,)`` float64       rad/m², 0 where absent
``break_frequencies``      ``(N, K)`` float64     Hz, NaN padding after each row
``segment_indices``        ``(N, K+1)`` float64   NaN padding after each row
``lower_bound_hz``         ``(N,)`` float64       NaN = no bound
``upper_bound_hz``         ``(N,)`` float64       NaN = no bound
``table_frequencies``      ``(N, M)`` float64     Hz, NaN padding after each row
``table_stokes_q/u/v``     ``(N, M)`` stored type Jy, NaN padding after each row
``table_faraday_rotation`` ``(N,)`` UTF-8         ``intrinsic``, ``rotated`` or empty
========================== ====================== ===================================

The piecewise datasets are present only when the payload has the block, and
likewise the table datasets. A reader that ignores the group sees only the
reference-segment power law; ``pyradiosky_file`` reads the group too and
restores the same blocks on the rows its flux limit and region keep. Exports
that cannot hold the full spectrum
(``to_pyradiosky``, ``write_bbs``) refuse it instead of approximating it;
``PointSourceData.sampled_at(frequencies)`` turns it into explicit tables on
stated channels when that is wanted.

.. _point-file-frames:

Coordinate frames of point-source files
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Point sources are always stored in ICRS: ``ra_rad``/``dec_rad`` are ICRS, and
``stokes_q``/``stokes_u`` are IAU North-through-East components in the ICRS
tangent basis of that direction. A pyradiosky point file (``pyradiosky_file``,
``skyh5_multifile``, or ``load_skyh5`` on a file not written by RadioSim) may
store its components in another astropy frame. Both loaders then do the
same thing, before the flux cut, the ``region`` filter or the spectrum read the
sources:

- **ICRS** files are read exactly as stored.
- **Positions** in any other frame are transformed to ICRS with astropy's
  ``SkyCoord.transform_to``, honouring the ``equinox`` and ``obstime`` the
  file stores (FK4 and FK4NoETerms default ``obstime`` to the equinox, as
  astropy defines them). The result is astropy's transform to float64
  rounding; the ``region`` filter therefore selects on ICRS positions.
- **Stokes Q/U** are rotated from the file frame's North/East basis into the
  ICRS basis: ``Q + iU`` is multiplied by ``exp(2i chi)``, where ``chi`` is
  the position angle of the file frame's North, measured North through East
  in the ICRS basis at each source. Every channel of a per-channel spectrum is
  rotated by the same angle. ``chi`` is the direction of the exact derivative
  of astropy's transform, evaluated in closed form for

  - frames whose path to ICRS is a chain of rotation matrices: FK5 at any
    equinox, FK4NoETerms, Galactic, Supergalactic, and the barycentric
    ecliptic frames (BarycentricMeanEcliptic, BarycentricTrueEcliptic and
    CustomBarycentricEcliptic);
  - FK4, whose E-terms of aberration make the map slightly non-rigid: they
    are differentiated analytically.

  At a pole of the file frame, North is the limit along the stored longitude.
- **Stokes I and V** are unchanged; they do not depend on the basis.

pyuvsim does not rotate: it transforms the positions of such a file to ICRS and
keeps Q and U as the file stores them, in the file frame's basis (checked with
pyuvsim 1.4.2 on FK5, FK5-B1950, FK4 and Galactic files). A polarized
point file in a frame other than ICRS therefore gives different linear
polarization in RadioSim and in pyuvsim. Convert the file to ICRS, Q and U
included, to compare the two.

Any other frame (CIRS, GCRS, the geocentric ecliptic frames, ...) has
aberration and other direction-dependent terms and no exact rotation here: a
file in such a frame loads at its astropy ICRS positions if every Q and U is
zero, and a linearly polarized one raises
``radiosim.core.sky.support.point_frames.UnsupportedPointFrameError`` (a
``ValueError``) naming the file and its frame. The same error is raised for
a time-dependent frame stored without an ``obstime``, and for a frame
astropy cannot transform to ICRS (for example ``altaz`` without a
location). Every file of a ``skyh5_multifile`` set must use the same frame.

.. _skyh5-file-rules:

What the skyh5 loaders accept
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``pyradiosky_file`` and ``skyh5_multifile`` share the rules below for the
contents of a skyh5 file, and an error about a file names it. Where the two
loaders still differ is listed at the end of this section.

- **Entries.** A missing entry, or one of the wrong kind, is an error.
  ``Header/history`` may be absent, and so may ``Header/hpx_order``, which is then
  RING. Text may be stored as fixed- or variable-length strings.
- **HEALPix frames.** ICRS and Galactic, written in lower case (``icrs``,
  ``galactic``) as pyradiosky writes them and astropy knows them; ``ICRS`` or
  ``Galactic`` is refused by name. Older layouts that state the frame in a text
  ``Header/hpx_frame`` or ``Header/frame`` are read as pyradiosky reads them. A
  file that states no frame at all is refused, naming the missing entries;
  RadioSim does not assume ICRS for it.
- **Stokes rows.** A HEALPix ``Data/stokes`` stores all four Stokes parameters,
  ``(4, Nfreqs, Ncomponents)``; a file with fewer rows is refused. Q and U, or
  V, that are exactly zero in every channel and pixel (of every file of a
  set) are not loaded, so an I-only map stays I-only.
- **Stokes U** is the IAU convention, position angle North through East, in
  the (North, East) basis of the file's own frame, on every route RadioSim
  writes and reads; pyradiosky's ``coherency_calc`` reads it the same way. A
  file from another tool whose U runs North through West needs
  ``tangent_polarization_frame.position_angle: north_through_west`` on its
  source.
- **Conventions record.** Every file ``save_skyh5`` writes carries the root
  attribute ``radiosim_skyh5_conventions``, a JSON object with exactly the keys
  ``schema_version`` (``radiosim.skyh5-conventions.v1``), ``stokes_u``
  (``iau_north_through_east``), ``tangent_basis`` (``file_frame_north_east``),
  ``validated_pyradiosky_version`` (``1.1.0``, the release the U reading was
  checked against), ``writer_pyradiosky_version``, ``stored_kelvin``
  (``rayleigh_jeans``) and ``brightness_conversion`` (the saved model's
  Stokes-I label). Every reader refuses a record whose values it does not read
  exactly; a file without one is read as described here.
- **Native polarization record.** A HEALPix file written through the native
  route carries ``radiosim_polarization_materialization``. Every reader
  verifies it against the stored words; ``pyradiosky_file`` and
  ``skyh5_multifile`` then attach its canonical tangent frame and identity,
  and ``pyradiosky_file`` without ``frequencies`` keeps the saved channel
  order, as ``load_skyh5`` does. A file written with the retired ``-U``
  profile ``pyradiosky_1_1_0_theta_phi_v1`` is refused with
  ``RetiredNativeProfileError``. A ``skyh5_multifile`` set may not mix native
  and other files. What the route can write is limited; see
  :ref:`native-skyh5-limits`.
- **Temperature laws.** Stored kelvin are Rayleigh-Jeans unless
  ``file_temperature_law`` says otherwise; see the brightness convention
  section above.
- **Point sets.** The files of a ``skyh5_multifile`` point set must hold the same
  sources at the same positions: no source may move by more than 1e-9 rad (about
  0.2 milliarcsecond) on the sky between files, at any position.
- **Channels** at most 1 Hz apart are the same channel, and a file or set that
  holds two such channels is rejected.
- **Negative sources.** ``pyradiosky_file`` cuts on flux only when
  ``flux_limit`` is stated, and ``skyh5_multifile`` has no flux cut, so a model
  with negative sources (CLEAN components, the pixels of a zero-mean map) reads
  back whole. ``flux_limit: 0.0`` removes the negative ones.
- **One channel.** A ``full`` point file with one channel is one exact sample,
  valid at that frequency. A one-channel ``subband`` file holds a band average:
  ``pyradiosky_file`` loads it flat with a warning, or refuses it under
  ``spectral_loss_policy: error``; ``skyh5_multifile`` reads it as that
  channel's value.
- **Fallback index.** Beside a sampled spectrum both loaders store the log-log
  slope between its lowest and highest channel, or 0 where the fluxes differ in
  sign or one is zero, or there is one channel. Only code that drops the sampled
  spectrum reads it.
- **Reference frequency.** A point file without ``reference_frequency_hz`` is
  referenced to its lowest channel, whatever the order the channels are stored in.
- **Units.** Point files hold flux densities (``Jy`` with any prefix); ``K sr`` is
  rejected. HEALPix files hold temperatures or surface brightnesses in any unit
  astropy spells, ``MK`` being megakelvin, and also in the spellings ``JY/SR``,
  ``JY/STERADIAN``, ``KELVIN`` (in any case) and ``K_RJ`` / ``K (RJ)`` with any
  prefix other than one that makes the whole unit upper case. A logarithmic or
  structured unit (``dex(K)``, ``mag(K)``, ``(K, K)``) is refused. A temperature
  with an SI prefix, any from ``qK`` to ``QK``, is scaled onto kelvin exactly:
  each value is the stored value times the exact prefix, rounded once to
  float64. Positive powers of ten up to 10^22 are exact float64 values, so a
  prefix up to 10^±22 multiplies or divides by an exact number. For the
  prefixes beyond 10^±22 (``q``, ``r``, ``y``, ``Y``, ``R``, ``Q``) no float64
  holds the power of ten, so they are computed in integer arithmetic, about
  0.7 µs per value.
- **Temporary copy.** pyradiosky cannot read a variable-length string, a missing
  ``Header/history``, or a HEALPix unit spelled ``JY/SR`` or ``K_RJ``. When such a
  file is read through pyradiosky (every ``pyradiosky_file`` load, and a point
  file in ``skyh5_multifile``), the whole file is copied into a new folder under
  the system temporary folder (Python's ``tempfile.gettempdir()``, which follows
  ``TMPDIR``), those entries are rewritten in the copy, and the folder is removed
  after the read. The copy is as large as the file, so the temporary folder needs
  that much free space. The original file is only read, never written. If the
  copy cannot be made (the file cannot be read, or the copy cannot be written),
  the loader raises
  ``radiosim.core.sky.loaders._skyh5.TemporaryCopyError`` (an ``OSError``) naming
  the file and the folder.

The two loaders differ for these files:

- ``skyh5_multifile`` builds a set from files of one channel each and refuses a
  file with more; ``pyradiosky_file`` reads any number of channels.
- A file whose name does not end in ``.skyh5`` (for example ``.h5``) loads through
  ``skyh5_multifile``; ``pyradiosky_file`` needs ``filetype="skyh5"`` for it.
- A NESTED HEALPix file comes back NESTED from ``pyradiosky_file`` and RING from
  ``skyh5_multifile``. For the full-sky and partial NSIDE-4 files tested, the
  maps and pixel numbers are identical after reordering to RING.

.. _native-skyh5-limits:

Limits of the native HEALPix export
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``save_skyh5`` and ``to_pyradiosky`` write a HEALPix map through the native route
when the map carries ``polarization_materialization``: after a
``tangent_polarization_frame`` declaration on a linearly polarized map, for
example, or from a polarized ``pysm3`` or ``fits_image`` load or a native file
read back. The route accepts less than ``HealpixData`` does, and raises
``ValueError`` otherwise:

==================================== ==========================================
The map must have                    Message otherwise
==================================== ==========================================
explicit pixel IDs (``hpx_inds``)    ``sorted child requires explicit pixel IDs``
at most 65536 stored pixels          ``endpoint dimension limit``
at most 1024 channels                ``endpoint dimension limit``
the ICRS frame                       ``expected icrs owner``
RING ordering                        ``expected ring owner``
all four Stokes maps                 ``sorted child requires all Stokes components``
==================================== ==========================================

A full-sky map without ``hpx_inds`` is refused at any NSIDE, and with them the
largest full-sky map is NSIDE 64 (49152 pixels). The route never overwrites: an
existing file is refused (``destination exists``) even with ``clobber=True``.

A map without the attachment goes through the plain route, which has none of
these limits. To save a larger, dense or Galactic polarized map, build a new
``HealpixData`` from its arrays without ``tangent_polarization_frame`` and
``polarization_materialization``. The file holds the same Stokes values in the
same IAU convention; only the identity record is missing from it.

.. _bbs-files:

BBS / DP3 / WSClean sky model files
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The ``bbs`` loader reads text sky models with a format line,
``# (Name, Type, Ra, Dec, I, ...) = format`` or ``Format = Name, Type, ...``.
``Column='value'`` gives the value of an empty field, and the column still has
a field in every row; ``Column=fixed'value'`` gives the value of every row, and
the column has no field in the rows. Single and double quotes are equivalent,
and ``Column=value`` without quotes is a default, as OSKAR reads it (DP3
refuses it). A column with an empty name takes a field that is not read. Column
names may be separated by commas or by blanks; the rows use the same
separator. In a row, a separator inside quotes or square brackets does not
split, and the quotes around a value are removed, as both DP3 and OSKAR read
it. ``LogarithmicSI`` is read by its first character, in either case, as DP3
and OSKAR read it: ``t``, ``y`` or ``1`` is true and ``f``, ``n`` or ``0``
false. Any other first character is refused, as DP3 refuses it (OSKAR reads it
as true); that includes a blank inside quotes, so ``' t'`` is refused, because
both readers remove the quotes but not the blanks inside them.

A file without a format line is read in one of two layouts, chosen by its first
row: a right ascension in the first column is OSKAR's numeric layout (angles in
degrees; a row of 11 numbers is OSKAR's older row without a rotation measure,
and one of 10 is refused, where OSKAR skips that line and reads the rest of the
file; as in OSKAR, a row ends at a field that starts with ``#`` and after its
twelfth number, and a warning counts the rows with fields after the twelfth),
and a source type in the
second column is DP3's default layout, ``Name, Type, Ra, Dec, I, Q, U, V,
MajorAxis, MinorAxis, Orientation``, comma-separated.

A position is read from ``Ra`` and ``Dec``, or from the columns DP3 and OSKAR
define for it: ``RaD`` and ``DecD`` in degrees (both readers), OSKAR's
``ra_deg`` and ``dec_deg``, and DP3's parts ``RaH``, ``RaM``, ``RaS``,
``DecH``, ``DecM`` and ``DecS``, which DP3 adds as hours or degrees, minutes
and seconds. A format that gives a coordinate in more than one of these, or in
none, is refused. OSKAR refuses every such format and DP3 all but ``RaD`` with
``ra_deg``, a name DP3 does not read. OSKAR also refuses DP3's ``RaH``,
``RaM``, ``RaS`` as three right-ascension columns; RadioSim reads them as DP3
does. A position that is not finite is
refused, as DP3 refuses it. An empty ``Ra`` or ``Dec`` field reads as 0, as
OSKAR reads it.

Where DP3 and OSKAR read the same row differently, the loader asks which
reading is meant. Each of these options has no default; it is required when
the file has what it concerns, refused when the file has none, and recorded in
``provenance.reader_conventions``. A row whose Stokes I ``flux_limit``
removes needs none of them: it is still checked, but it is not asked, and it
does not shape the model. An option that only such rows would need is refused.
An empty Stokes I field is removed this way only by a limit above 1 Jy (DP3
reads it as 1 Jy, OSKAR as 0 Jy); a row without its Stokes I field, or a
format without the column, still needs ``empty_field_convention``, since
OSKAR refuses it:

- ``plain_angle_unit`` (``rad`` or ``deg``): the unit of an ``Ra`` or ``Dec``
  written as a bare number, with no unit and no sexagesimal separators, in a
  file with a format line or in DP3's default layout. OSKAR reads such a value
  as radians; what DP3 reads was not checked. OSKAR's numeric layout is in
  degrees and does not use it.
- ``empty_field_convention`` (``dp3`` or ``oskar``): an empty or missing
  Stokes I, and a ``GAUSSIAN`` row's empty or missing axis (or orientation,
  with unequal axes). ``dp3`` reads them as 1 Jy, 1 arcsec and 1 deg.
  ``oskar`` reads an empty field as 0, as OSKAR and WSClean do, and refuses a
  file without a Stokes I column and a row with fewer fields than its format
  line, whatever its flux, as OSKAR refuses them. A format line with a column
  that has a fixed value (``Type=fixed'POINT'``) also needs this option, since
  the readers differ on every row: under ``dp3`` the column takes no field and
  every row gets the value, as DP3 reads it; under ``oskar`` it takes a field
  of every row, which is read, and the fixed value is not used, as OSKAR reads
  it.
  A file without a format line is not checked for short rows: OSKAR reads such
  a file in its numeric layout. It is not all of OSKAR's reading: OSKAR also
  refuses a row with more fields than its format line, which ``oskar`` reads
  without the extra fields, and a ``GAUSSIAN`` row with an empty major axis
  loads as a point.
- ``polarization_spectrum`` (``fixed`` or ``follows_stokes_i``): Q, U and V of
  a row with a spectral slope and no ``RotationMeasure`` field. ``fixed`` keeps
  them at their values in the file at every frequency, as DP3 does;
  ``follows_stokes_i`` scales them by ``I(nu) / I(nu0)``, as OSKAR does.
- ``gaussian_shape_frame`` (``source`` or ``phase_center``): where the axes and
  orientation of a Gaussian are measured, on a row that does not state
  ``OrientationIsAbsolute`` true. ``source`` measures them at the source, as
  OSKAR does, which does not read the column. ``phase_center`` measures them in
  the (l, m) plane of the observation's phase centre, as DP3 reads a false or
  missing value. The file does not hold that phase centre, so it also needs
  ``gaussian_phase_center_deg: [ra, dec]``. The ellipse is converted to the
  source's own plane at load; a source 90 deg or more from the phase centre is
  refused. DP3 evaluates the Gaussian factor at the phase centre's (u, v)
  without the w term, so its prediction agrees with the converted shape for
  w = 0 and departs from it as w grows: by up to 0.006, 0.025 and 0.064 of the
  flux for a 100 x 40 arcsec source about 0.5, 2 and 5 deg away (20000 random
  baselines, each of u, v and w within 1500 wavelengths, DP3's formula evaluated
  in Python).

.. code-block:: yaml

   sky_model:
     sources:
       - kind: bbs
         filename: sky.txt
         plain_angle_unit: deg
         polarization_spectrum: fixed
         gaussian_shape_frame: phase_center
         gaussian_phase_center_deg: [123.4, 48.2]

Two rows refused only after every row is read are checked per row: an
ordinary-polynomial row with Stokes I = 0 (in the model's flux precision) that
carries Q, U or V that follow Stokes I, and, with a ``region``, a position the
region filter refuses. Arithmetic beyond the floating-point range while a
polarized row is evaluated is reported with the fields involved. A file that is
not UTF-8 text raises Python's ``UnicodeDecodeError``, which names neither the
file nor the line.

:func:`~radiosim.core.sky.write_bbs` writes a point-source model so that the
loader reads it back to the same sources, and raises ``ValueError`` for a model
the format cannot hold. Numbers carry every digit of their float64 value.
Positions are written in degrees; a position whose radians no degree value
reproduces comes back one unit in the last place away (at most 8.9e-16 rad). It
always writes ``OrientationIsAbsolute='true'`` with Gaussian sources, because
RadioSim's position angle is measured from the north at the source. Five things
are not kept: load-time settings (precision, brightness conversion, provenance,
model name); an all-zero rotation-measure or morphology block or a one-column
``spectral_coeffs`` (read back as ``None``); the absence of a name (an unnamed
source gets ``<model name>_<index>``); a source ``ref_freq`` of 0 in a model
with a reference frequency (read back as that frequency); and the
``spectral_index`` of an ordinary-polynomial source, which the file has no
place for (read back as ``c_0 / I``). The last four do not change an
evaluated spectrum.

.. _bbs-polarization:

Polarization in BBS / DP3 sky models
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The ``bbs`` loader (``kind: bbs``, :func:`~radiosim.core.sky.loaders.bbs.load_bbs`)
reads BBS/makesourcedb, DP3 and WSClean text sky models. In a file with a
format line, its polarization fields follow DP3. A row with a
``RotationMeasure`` (rad/m\ :sup:`2`) has, at every frequency,

.. math::

   Q(\nu) + iU(\nu) = I(\nu)\, p\, e^{2i(\chi_0 + \mathrm{RM}\,\lambda^2)},
   \qquad \lambda = c/\nu,

where ``I(nu)`` is the row's Stokes I spectrum and ``chi0`` the polarization
angle at ``lambda = 0``. The row gives ``p`` and ``chi0`` in one of two ways:

- ``PolarizedFraction`` and ``PolarizationAngle``: ``p`` and ``chi0``
  directly. ``PolarizationAngle`` is in **radians** and is the angle at
  ``lambda = 0``, not at the reference frequency. ``ReferenceWavelength``
  must be empty or ``0``.
- ``Q`` and ``U``: the Stokes values at ``ReferenceWavelength``
  ``lambda_ref`` (metres; default ``c / ReferenceFrequency``). Then
  ``chi0 = atan2(U, Q)/2 - RM lambda_ref**2`` and
  ``p = sqrt(Q**2 + U**2) / I(c / lambda_ref)``, where, as in DP3, that
  ``I`` comes from the logarithmic ``SpectralIndex`` polynomial even on a
  ``LogarithmicSI=false`` row. With the default ``lambda_ref`` this is simply
  ``Q`` and ``U`` at the reference frequency.

Without a ``RotationMeasure``, ``Q`` and ``U`` are the values at the
reference frequency, and ``PolarizedFraction``, ``PolarizationAngle`` and
``ReferenceWavelength`` are not allowed. A format-line default counts as a
value on every row. The loader stores each row as Q and U at its
``ReferenceFrequency`` with its rotation measure. The solvers then evaluate
Stokes I, and Q and U of a row with a ``RotationMeasure``, with DP3's formulas
above. They differ from DP3 in two places: Q, U and V of a row without a
``RotationMeasure`` follow ``polarization_spectrum`` (DP3's reading is
``fixed``), and V of a row with one follows Stokes I, as OSKAR reads it, where
DP3 keeps it fixed. Polarization combinations DP3 rejects raise ``ValueError`` naming the
source and the fields; so do two that RadioSim cannot store (a nonzero
``RotationMeasure`` without a ``ReferenceFrequency``, and a polarized row with
Stokes I = 0 at the reference frequency). The check is made on source rows;
patch rows are skipped first. A row with zero polarization has nothing to
rotate: it needs no ``ReferenceFrequency`` when it has no spectral terms and,
if it gives Q = U = 0 rather than a zero ``PolarizedFraction``, a
``ReferenceWavelength``. A zero-polarization row with a ``SpectralIndex`` and no
``ReferenceFrequency``, or with Q = U = 0 and neither reference, still raises
``ValueError``. A file without a format line (legacy
fixed columns) is read with ``Q`` and ``U`` at the reference frequency
rotated by its ``RotationMeasure``.

Declaring the tangent-polarization frame
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``stokes_q`` and ``stokes_u`` are not self-describing numbers. They are the
components of a linear-polarization tensor in a **tangent basis at each
direction**, and two catalogs that disagree about that basis disagree about the
sky while carrying identical columns. RadioSim therefore stores the convention
explicitly, in the frozen ``TangentPolarizationFrame`` record:

.. code-block:: python

   from radiosim.core.sky.containers import TangentPolarizationFrame

   frame = TangentPolarizationFrame.canonical("icrs")
   tuple(frame.as_mapping())
   # ('schema_version', 'coordinate_frame', 'axes', 'position_angle',
   #  'linear_complex', 'stokes_v')

The six keys are exhaustive and each carries a fixed meaning:

``schema_version``
   The literal ``radiosim.sky-tangent-polarization.v1``.
``coordinate_frame``
   ``icrs`` or ``galactic`` -- the frame whose pole defines the tangent basis.
``axes``
   ``north_east``: the basis is (North, East) at each direction, pole-transported
   from that frame's own pole.
``position_angle``
   ``north_through_east``, the IAU sense, for anything RadioSim stores.
``linear_complex``
   ``q_plus_i_u``: the linear pair is combined as ``Q + iU``.
``stokes_v``
   ``iau_incoming_r_minus_l``.

Point ``Q``/``U`` are defined in the local tangent plane of each catalog
direction and HEALPix ``Q``/``U`` in the local tangent plane of each pixel.
``V`` is a scalar and has no tangent basis. A point payload has no field for the
frame: its ``Q``/``U`` are canonical in the ICRS basis by definition. A
``HealpixData`` may carry one, and may also hold non-zero ``Q``/``U`` without
one, which RadioSim then reads as canonical in the map's own
``coordinate_frame``.

A **source** may use the HEALPix/CMB sense, in which the position angle runs
North through *West*. That reverses the sign of ``U`` alone. Declare the source
convention and let RadioSim convert it; the stored frame is always canonical:

.. code-block:: python

   stokes_q, stokes_u = TangentPolarizationFrame.to_canonical(
       stokes_q=stokes_q,
       stokes_u=stokes_u,
       position_angle="north_through_west",
   )

Relabelling a Galactic polarized map ``icrs``, rotating only pixel indices, or
copying ``Q``/``U`` through a coordinate conversion without the accompanying
spin-2 rotation are all different sky objects, not shortcuts.

In a YAML document the block sits on a sky source, with the same six keys:

.. code-block:: yaml

   sky_model:
     sources:
       - kind: test_sources
         polarization_fraction: 0.12
         stokes_v_fraction: 0.03
         tangent_polarization_frame:
           schema_version: radiosim.sky-tangent-polarization.v1
           coordinate_frame: icrs
           axes: north_east
           position_angle: north_through_east
           linear_complex: q_plus_i_u
           stokes_v: iau_incoming_r_minus_l

The block is optional except in one case: under ``execution.simulator: mmode``, a
source whose ``polarization_fraction`` option is non-zero and that has no block
is rejected during config validation with the ``mmode_polarization_frame`` issue
code. No other polarized source is checked; a polarized ``bbs`` file without the
block, for example, is accepted by ``mmode`` too and is read as described at the
end of this section. ``position_angle`` is the one key whose document value may differ from the stored one: a document may declare
``north_through_west`` to describe its own source, and the conversion above is
applied before storage.

The declaration describes what the source's **loader returns**. ``Simulator``
setup applies it to that output, after the loader runs and before sources are
combined or either solver (``rime`` or ``mmode``) reads the sky:

- ``position_angle: north_through_west`` negates ``U`` -- the point-source
  ``stokes_u`` column, its per-channel ``spectrum.stokes_u`` when present, and a
  HEALPix ``u_maps`` cube alike. ``I``, ``Q``, ``V`` and any rotation measure (a
  physical quantity, independent of the angle convention) are unchanged. The
  visibilities, and therefore ``scientific_sha256``, change accordingly; the
  resolved configuration in the result's provenance records the declaration
  exactly as written.
- ``coordinate_frame`` must name the frame the payload's ``Q``/``U`` are
  actually written in. Point-source ``Q``/``U`` are always in the ICRS tangent
  basis of their RA/Dec -- a pyradiosky point file in another frame is
  converted to that basis when it loads (see :ref:`point-file-frames`) -- so a
  point source admits only ``icrs``; a HEALPix map admits only its own frame. Any other value raises ``ValueError`` naming the
  source: RadioSim does not rotate a tangent basis here, and relabelling one
  would describe a different sky.
- A linearly polarized HEALPix payload then carries the canonical frame,
  attached through the container's stored-native identity
  (``HealpixData.tangent_polarization_frame`` and
  ``polarization_materialization``).
- Such a payload combines with other sources -- a point catalogue in a hybrid
  run, other HEALPix maps, or point sources binned into a ``healpix_map``
  result -- whenever every polarized contribution is canonical IAU
  north-through-east in one coordinate frame. Each attached input is first
  validated against its stored values; the combined HEALPix payload then
  carries a fresh canonical identity for the combined values, in the frame of
  that payload, exactly as a single canonically framed source does. Q/U are
  added as stored, never flipped again. ``prepare_sky_model`` still refuses,
  naming the reason, a combination whose frame cannot be carried: HEALPix
  inputs in different coordinate frames, linearly polarized point sources
  (ICRS tangent basis) binned into a Galactic map, or a ``point_sources``
  result, which would convert the attached map. RadioSim does not perform the
  spin-2 rotation that the frame mismatches would need.
- A loader that already returns the canonical frame admits only the matching
  canonical declaration. ``pysm3`` with ``include_polarization: true`` is such a
  loader: PySM3 writes the HEALPix/COSMO convention, and the loader converts it
  to IAU and attaches the canonical ICRS frame itself, so declaring
  ``north_through_west`` on it -- which would flip ``U`` a second time -- is
  rejected. ``pyradiosky_file`` and ``skyh5_multifile`` are such loaders for a
  file written through RadioSim's native polarization route, which records its
  canonical frame.

A source without a ``tangent_polarization_frame`` block is read as canonical
IAU ``icrs`` (point) or canonical in the map's own frame (HEALPix). Nothing
warns when its file used the other sense of ``U``, so declare
``north_through_west`` whenever it did.

FITS Images
-----------

``kind: fits_image`` loads a WCS FITS image (a 2-D image, a frequency cube,
or a Stokes and frequency cube) for both purposes it is used for: smooth
diffuse maps (single-dish surveys, foreground cutouts) and interferometric
images with compact sources (CLEAN or model images). It has two routes, and
``representation`` (required, no default) chooses one.

.. code-block:: yaml

   sky_model:
     sources:
       - kind: fits_image            # a diffuse map on HEALPix
         filename: haslam_cutout.fits
         representation: healpix_map
         nside: 256
         resampling: interpolate
         output_frame: icrs          # required for a non-ICRS image
       - kind: fits_image            # a model image, one source per pixel
         filename: field-model.fits
         representation: point_sources

``healpix_map``
   The image is resampled onto a full-sky HEALPix grid. ``nside`` and
   ``resampling`` are required, with no default:

   * ``interpolate``: each HEALPix pixel takes the image's surface brightness
     at its centre, by bilinear interpolation in the image grid
     (``reproject.reproject_to_healpix``, ``order="bilinear"``), the
     convention of reproject-based pipelines.
   * ``flux_conserving``: each image pixel's flux (its brightness times its
     own projected solid angle) is split equally over ``k x k`` sub-pixels
     (``k`` makes a sub-pixel at most half a HEALPix pixel wide), and each
     sub-pixel's flux is shared among the four HEALPix pixels around its
     centre with healpy's bilinear interpolation weights, which sum to 1: the
     transpose of bilinear interpolation. The total flux is conserved to
     rounding (1e-11 relative on a 2 arcmin beam, where ``interpolate`` at
     NSIDE 128 recovered 157.67 Jy of 1 Jy on a pixel centre and 2e-53 Jy
     half a pixel away). Giving each sub-pixel whole to the HEALPix pixel
     that contains it instead quantizes each pixel's share to whole
     sub-pixels; along HEALPix base-pixel seams that error is coherent, and it
     was measured at up to 4.6e-3 of the flux in long-baseline visibilities,
     not falling as the resolution grows.

   The HEALPix solver puts each pixel's flux at the pixel centre, so both
   methods misplace structure finer than a few HEALPix pixels, and that error
   lands in the long-baseline visibilities, not in the total flux. The route
   therefore refuses an image whose resolution is below ``resolution_limit``
   HEALPix pixel widths (the square root of the pixel solid angle). The
   resolution is the restoring beam's minor axis ``BMIN`` when the header
   records ``BMAJ``/``BMIN``, else the smaller image pixel side at the
   reference pixel. The error names the NSIDE that would pass, the memory its
   maps take, and the point-source route. ``resolution_limit`` may be set on
   the source; it is written to provenance with the resolution it was
   checked against.

``point_sources``
   Every image pixel with a nonzero value becomes a point source at the exact
   sky position of its centre (in ICRS), with a per-channel flux table: the
   pixel's brightness times its own projected solid angle (a ``Jy/pixel``
   value is the flux itself). Nothing is resampled. This is the route for
   compact emission. ``nside``, ``resampling``, ``resolution_limit`` and
   ``output_frame`` belong to the HEALPix route and are refused here. An
   image loaded this way carries no source sizes. Its cost grows with the
   number of nonzero pixels.

Axes and coverage
^^^^^^^^^^^^^^^^^

Every axis is read through ``astropy.wcs``, so it does not matter whether the
header writes increments as ``CDELTi``, ``PCi_j`` or ``CDi_j``.

The spectral axis may be ``FREQ``, or one of these, which are converted to
frequency (FITS WCS paper III; ``nu0`` is the rest frequency):

============ ==================================== ================
``CTYPE``    Frequency                            Needs
============ ==================================== ================
``WAVE``     ``c / lambda`` (vacuum)
``WAVN``     ``c k``
``AFRQ``     ``omega / 2 pi``
``VRAD``     ``nu0 (1 - v/c)``                    rest frequency
``VOPT``     ``nu0 / (1 + v/c)``                  rest frequency
``ZOPT``     ``nu0 / (1 + z)``                    rest frequency
``VELO``     ``nu0 sqrt((1 - v/c) / (1 + v/c))``  rest frequency
``BETA``     the same, with ``v/c`` the value     rest frequency
============ ==================================== ================

The rest frequency comes from ``RESTFRQ`` or ``RESTWAV``. The provenance notes
record the conversion. The frequencies are those of the header's own
``SPECSYS``: no correction from, say, ``LSRK`` to the telescope's frame is made,
for a ``FREQ`` axis neither. The AIPS spellings ``FREQ-LSR``, ``FELO-HEL`` and
``VELO-LSR`` are understood; ``VELO-xxx`` needs the ``VELREF`` card that says
whether the velocity is optical or radio. Anything else (``AWAV``, ``ENER``, a
missing rest frequency) raises ``FitsSpectralAxisError``, and an axis of several
planes with another name, ``CHANNEL`` or none for example, raises
``FitsAxisError``.

Each plane is the Stokes parameter its ``STOKES`` code names (1 to 4: I, Q, U,
V), a single plane too; without a ``STOKES`` axis it is Stokes I. A file that
holds only Q, U or V loads with zero Stokes I, with a warning and a provenance
note, so separate files per Stokes parameter can be listed as separate sources
and add up. An image of correlation products (``XX``, ``RR``, ...) raises
``FitsStokesAxisError``.

On both routes the provenance carries the image's own footprint, on an ICRS
HEALPix grid at NSIDE 256. A patch is ``partial_sky``; only an image that covers
the whole sphere is ``full_sky``. Blank (``NaN``) pixels are not covered, pixels
that hold zero are. The footprint includes the HEALPix pixels the image's edge
touches, and a ``region`` cuts it.

Resolution limit
^^^^^^^^^^^^^^^^

The starting values were measured against visibility error. A circular
Gaussian of FWHM ``theta`` (a beam-limited image of one point source, 48
image pixels per FWHM, SIN projection, 6 FWHM across) was loaded on the
HEALPix route and compared with its own pixels as point sources (exact WCS
centres, flux the brightness times each pixel's exact solid angle: the
image's samples as delta functions), by a direct sum over 720 3-D baselines
up to ``1 / theta``, the longest baseline an image of that resolution
measures. Each case is the largest ``|V_healpix - V_points|`` over those
baselines, as a fraction of the source flux, against
``r = theta / (HEALPix pixel width)``. The positions were both HEALPix poles
and points 0.1, 0.5, 1 and 2 degrees from them; Galactic images at
``b = 90`` and ``b = -89.5`` under ``output_frame: native`` and an ICRS image
at the North Galactic Pole under ``output_frame: galactic``; the polar-cap vertices at
latitude ``+-41.81``; points along the polar-cap seams (longitude 0 and 90)
and across the polar-cap boundary; equatorial base-pixel vertices; and
uniformly random positions. The table gives the largest error over all
positions measured at each ratio, and the number of cases (position and
NSIDE) behind it:

.. list-table::
   :header-rows: 1

   * - r
     - ``interpolate``
     - ``flux_conserving``
   * - 3
     - 4.8e-2 (129)
     -
   * - 8
     - 4.8e-3 (129)
     -
   * - 12
     - 2.2e-3 (129)
     -
   * - 16
     - 1.3e-3 (129)
     -
   * - 20
     - 8.9e-4 (129)
     -
   * - 24
     - **6.7e-4** (198)
     - 1.4e-3 (240)
   * - 28
     - 5.5e-4 (129)
     - 1.1e-3 (190)
   * - 32
     - 4.4e-4 (94)
     - 8.4e-4 (240)
   * - 36
     -
     - **6.7e-4** (240)
   * - 40
     -
     - 5.6e-4 (240)
   * - 48
     -
     - 4.1e-4 (186)
   * - 64
     -
     - 2.6e-4 (104)

The ``interpolate`` cases were measured at NSIDE 128, 256 and 1024 (and at
2048 for the seam positions at ``r = 24``), the ``flux_conserving`` cases at
NSIDE 128, 256, 1024 and 2048; at each ratio the NSIDEs agree to two digits
(NSIDE 128 was not measured above ``r = 28`` for ``interpolate``: its image
would cross the SIN horizon).

``interpolate`` is limited by the HEALPix polar caps (latitude beyond
``+-41.81`` degrees in the output frame), where the pixel centres are not a
locally regular lattice near the poles and along the seams between base
pixels. Centred in the equatorial zone, the error was at most 2.1e-4 from
``r = 3`` on (48 random positions and the equatorial and polar-cap vertices,
NSIDE 128 to 1024). In the polar caps at ``r = 3`` a random position near a
seam reached 1.0e-3 (latitude -81.3 at NSIDE 128) and an image covering a
pole 4.8e-2. The pole error falls roughly as ``1 / r**2`` (``r**2`` times it
stays between 0.31 and 0.45 from ``r = 3`` to 32): 8.5e-4 at 20 and 6.6e-4 at
24, the same at either pole, at each NSIDE measured, and for a Galactic pole
under ``output_frame: galactic``. ``flux_conserving`` also falls roughly as
``1 / r**2`` (``r**2`` times the largest error between 0.83 and 1.07 from
``r = 24`` to 64); its worst positions are the equatorial base-pixel
vertices, and its size is consistent with the smoothing of the deposit,
which spreads each sub-pixel's flux over about two HEALPix pixels.

The starting values are the smallest measured ratio at which the largest
error over every case measured is at most 6.7e-4, a third below 1e-3:
**24** for ``interpolate`` (6.66e-4, at a pole) and **36** for
``flux_conserving`` (6.74e-4, at an equatorial vertex). Both errors fall
steadily with ``r`` at the ratios measured above those values. These are
measurements over the cases listed, not a bound proven for every position. A
``resolution_limit`` the document sets replaces the method's starting value;
for example, an image whose emission lies in the equatorial zone of the
output frame was within 2.1e-4 with ``interpolate`` at ``r = 3`` in the cases
measured.

The image's own sampling adds an error that the NSIDE does not change:
bilinear interpolation and the sub-pixel deposit both reconstruct the sky
between image pixels. Measured at the starting values on NSIDE 256 (a pole,
an equatorial vertex and 8 random positions): 2.1e-2 (``interpolate``) and
1.1e-2 (``flux_conserving``) with 4 image pixels per beam, 5.9e-3 and 3.2e-3
with 8, against 6.7e-4 at most with 48. An image sampled at a few pixels per
beam therefore does not reach 1e-3 on the HEALPix route at the starting
values; the point-source route, the reference of this measurement, has no
such term.

Frames and linear polarization
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The image frame is read from its WCS (``RADESYS``, ``EQUINOX`` and the axis
types: ICRS, FK5, FK4, FK4-NO-E, Galactic, and the other frames astropy maps
from a WCS). A HEALPix map is ICRS or Galactic. ``output_frame`` is required,
with no default, for any image that is not ICRS:

* ``icrs``: ICRS HEALPix pixels, Q/U in the ICRS basis;
* ``galactic``: Galactic HEALPix pixels, Q/U in the Galactic basis (a
  GLON/GLAT image is then not rotated at all);
* ``native``: the image's own frame, accepted for an ICRS or Galactic image
  and refused for any other (FK5, FK4, ecliptic, ...), since no HEALPix map
  is in those frames.

A linearly polarized image (any nonzero Stokes Q or U) must state, in
``polarization_reference``, what its Q/U angle is measured from:
``frame_north`` (the local North of its WCS frame) or ``image_vertical`` (the
image's ``+y`` pixel axis). Both are read in the sky's North-through-East
sense; a source declaring ``tangent_polarization_frame.position_angle:
north_through_west`` has its U negated before the rotation below (and the
declaration is then applied as the canonical one). The statement is refused
for an image without linear polarization.

Q and U are resampled in the image's own basis and then turned, at each
output pixel (each HEALPix pixel centre, or each point source), into the
output frame's North-through-East basis by ``exp(2i psi)``: ``psi`` is the
position angle of the image's reference direction there, from the exact
pushforward of frame North through astropy's transform
(``radiosim.core.sky.support.point_frames.frame_north_position_angle``, the
rule point files follow), plus, under ``image_vertical``, the angle of the
image axis from frame North. Before this, a Galactic image's Q/U were stored
unrotated as ICRS-basis values: 76.35 degrees off at ``(l, b) = (60, 30)``. A
polarized image in a frame whose transform has no exact basis rotation (one
whose path to ICRS is neither a chain of rotation matrices nor FK4's, such as
ITRS) is refused; the same image without Q/U loads. The provenance note records the WCS frame and every
statement.

A polarized Galactic map cannot be combined with a polarized ICRS map or have
polarized point sources binned into it; ``prepare_sky_model`` refuses both,
and a ``hybrid`` run keeps them apart.

Units
^^^^^

``BUNIT`` is required. ``Jy/pixel`` is divided by each pixel's own projected
solid angle (computed from the WCS; on a SIN image the parent's single
reference-pixel area was 6.4% off at 20 degrees from the centre and 15% at
30). A ``Jy/beam`` image is the sky convolved with its restoring beam; it is
converted with the beam area ``pi BMAJ BMIN / (4 ln 2)`` and loads, on either
route, only with ``beam_convolved: true``, the statement that its pixels
carry that blur (written to provenance). The statement is refused for any
other unit. A model image of the unblurred sky is written in ``Jy/pixel``.

HEALPix Sky Maps
----------------

Convert point sources to multi-frequency HEALPix maps:

.. code-block:: python

   import numpy as np
   from radiosim.core.sky import materialize_healpix_model

   frequencies = np.linspace(100e6, 200e6, 11)
   sky_healpix = materialize_healpix_model(
       sky,
       nside=64,
       frequencies=frequencies,
   )

Convert a HEALPix-only model back to a point-source view explicitly:

.. code-block:: python

   from radiosim.core.sky import materialize_point_sources_model

   point_view = materialize_point_sources_model(
       sky_healpix,
       frequency=100e6,
       lossy=True,
   )

Every pixel with emission becomes one source at the pixel centre, whatever
the sign of its Stokes I, and keeps its Q/U/V: a mean-subtracted or
interferometric map stays zero-mean. Only a pixel that is exactly zero in
every map and channel is left out. A non-finite or ``healpy.UNSEEN`` pixel
raises ``ValueError``; leave unobserved pixels out of the map with
``hpx_inds``. A positive ``flux_limit`` keeps only the sources at or above it
in Stokes I at the reference channel, so it also removes zero and negative
ones.

The sources carry the map's own Stokes values at every channel, as sampled
tables; no spectral law is fitted. They have no value between or outside the
map's channels, and asking for one raises. When the conversion is part of a
combination (``prepare_sky_model`` with ``allow_lossy=True``), a catalogue with
a power-law or other closed-form spectrum is evaluated at the map's channels
and joins them there. The ``mmode`` solver refuses sampled spectra
(``mmode_public_spectrum``), so it refuses a converted map; use ``rime``.

Both conversions return a model with the new payload alone. A model holding a
sky and its own conversion would count the emission twice, because a hybrid sky
is the sum of its payloads; the input model is not changed and still holds the
original.

``frequency`` is the channel whose map becomes the reference fluxes and their
reference frequency. Without it the model's ``reference_frequency`` is used,
and without that the map's only channel; a map of several channels with
neither is refused, so no channel is chosen for you. Under
``visibility.allow_lossy_point_materialization`` the ``Simulator`` states its
first observation channel (configured channels are strictly ascending, so it
is the lowest).

Lossy HEALPix-to-point conversion is never implicit. Simulator configs
must opt in with ``visibility.allow_lossy_point_materialization: true``
before requesting ``visibility.sky_representation: point_sources`` for a
HEALPix-only model.

The channel is found by the frequency-match rule below: a ``frequency``
between channels raises, and a matched channel is converted at, and labels
the points with, its own frequency.

.. _sky-frequency-policy:

Sampled spectra and off-grid frequencies
----------------------------------------

Some skies carry their brightness only at sampled frequencies: point
per-channel tables (pyradiosky ``full`` and ``subband`` files,
``skyh5_multifile``, the FITS point route), HEALPix cubes and FITS cubes.
RadioSim reads them only at their samples (owner decision D10):

* **One match rule.** A requested frequency *is* a sample when they are at
  most ``sky_model.frequency_match_tolerance_hz`` apart (absolute, 1 Hz unless
  set; ``0`` asks for exact equality). Every path uses it: the solvers, hybrid
  combination, point-to-HEALPix binning, HEALPix-to-point conversion, the
  loaders (a point file's ``reference_frequency_hz`` included) and the plots.
  The matched samples are relabelled with the requested frequencies; samples
  nobody asks for are dropped. HEALPix-to-point conversion is the one
  exception to the relabel: its points carry the matched channel's own
  frequency. 1 Hz at 100 MHz moves a
  slope ``-0.7`` flux by about 7e-9 relative; tighten it when that matters.
* **Off grid or out of band is refused** with ``OffGridFrequencyError``,
  naming every missing frequency. There is no nearest-channel fallback.
* **Resampling is explicit.** Declare it on the source, or call
  ``resample_sky_frequencies`` in Python. It is recorded in
  ``provenance.reader_conventions``:

  .. code-block:: yaml

     sky_model:
       sources:
         - kind: pyradiosky_file
           filename: catalogue.skyh5
           frequency_resampling: cubic      # cubic, loglog or nearest
           frequency_extrapolation: false   # true lets the rule leave the band

  ============ =========================================================== =========
  Rule         Definition                                                  Samples
  ============ =========================================================== =========
  ``cubic``    ``scipy.interpolate.interp1d(kind="cubic")`` along          4
               frequency: pyradiosky's ``subband`` rule, which pyuvsim
               uses. Can overshoot (a negative flux, or a Planck
               temperature that is not positive, is then refused).
  ``loglog``   WODEN's list-spectrum rule: log-log linear between the      2
               nearest sample and its neighbour towards the request,
               linear where either value is <= 0. Follows a power law
               to rounding; never negative for positive samples.
  ``nearest``  The nearest sample, ties to the lower one: the old lookup.  1
  ============ =========================================================== =========

  There is no default rule. Point tables are resampled in Jy, HEALPix cubes
  in the kelvin they hold. As guidance, not a default: ``loglog`` suits
  diffuse emission, ``cubic`` matches pyradiosky and pyuvsim, ``nearest``
  reproduces earlier RadioSim runs.
* **pyradiosky** ``subband`` **files** given observation frequencies are
  interpolated at load with pyradiosky's cubic rule, as pyuvsim does (point
  and HEALPix alike); ``full`` files are matched by the rule above.
* **A 2-D FITS image** (no spectral axis) is at no stated frequency. One
  observation channel takes it as it is; several need a stated spectrum,
  ``image_spectrum: flat`` (the same ``BUNIT`` value at every channel) or
  ``image_spectrum: power_law`` with ``image_frequency_hz`` and
  ``image_spectral_index`` (the index of the ``BUNIT`` quantity: a temperature
  index for a kelvin image, a flux index for a Jy image). A FITS cube keeps the
  planes the observation asks for; extra planes are allowed.

Public Sky API
--------------

The root ``radiosim.core.sky`` package is intentionally small. The stable
entry points are:

- constructors: ``create_empty()``, ``create_from_arrays()``, ``create_test_sources()``
- transforms: ``prepare_sky_model()``, ``materialize_healpix_model()``,
  ``materialize_point_sources_model()``, ``with_memmap_backing()``
- IO: ``load_skyh5()``, ``save_skyh5()``, ``to_pyradiosky()``, ``write_bbs()``
- discovery: ``estimate_healpix_memory()``, ``list_all_models()``,
  ``get_catalog_info()``

Lower-level implementation helpers remain in their defining modules and
are not part of the root public contract.

Flux Limits
-----------

Control simulation speed with flux limits:

.. code-block:: python

   # Only sources brighter than 1 Jy
   sky = load_gleam(
       flux_limit=1.0, max_rows=10000, precision=precision,
       vizier_host="vizier.cfa.harvard.edu",
   )

   # Include fainter sources (slower)
   sky = load_gleam(
       flux_limit=0.1, max_rows=10000, precision=precision,
       vizier_host="vizier.cfa.harvard.edu",
   )

Spectral Index
--------------

Source fluxes are scaled with frequency using spectral index:

.. math::

   S(\nu) = S_0 \left(\frac{\nu}{\nu_0}\right)^{\alpha}

where :math:`\alpha` is the spectral index (typically -0.7 to -0.8) and
:math:`\nu_0` is the catalog reference frequency (stored per model).

Sky Model Selection Guide
-------------------------

.. list-table::
   :header-rows: 1

   * - Use Case
     - Recommended Model
   * - Quick testing
     - ``create_test_sources()``
   * - Point source calibration
     - ``load_gleam()``
   * - Diffuse emission
     - ``load_diffuse_sky(model="gsm2008")``
   * - Full sky simulation
     - ``prepare_sky_model([gleam, gsm])``
   * - Custom science
     - ``create_from_arrays()``

Parallel Sky Loading
--------------------

``execution.sky_loading`` controls how the sources in ``sky_model.sources``
are loaded concurrently. ``executor: auto`` (the default) uses a thread pool
for catalog queries, and a process pool for diffuse, synthetic and file
loaders only when that is safe. Every process pool uses the ``spawn`` start
method on every platform, and a spawned worker re-executes the script that
started the run before it loads anything. Whether that script guards its
top-level code cannot be checked, so whenever a worker would re-execute a
user script (or a ``python -m`` module) ``auto`` uses threads instead and
records the reason. The reason does not name the script (the log does), so
renaming a script does not change ``provenance_sha256``, with one exception: a
script named ``ipython.py`` keeps the process pool, because Python's
``multiprocessing`` takes that name for the IPython launcher and does not
re-execute it. The run's history carries the requested and the actual
executor as a ``RADIOSIM_SKY_LOADER_JSON=`` line, so guard-less scripts such
as:

.. code-block:: python

   from radiosim.api.simulator import Simulator

   sim = Simulator.from_yaml("config.yaml")
   sim.run()

work unchanged. On measured diffuse workloads threads were as fast as
processes (pygdsm, healpy and NumPy release the GIL for most of the work, and
a process pool pays worker start-up plus pickling every finished map back to
the parent).

``executor: process`` is always honoured when requested explicitly, so a
script that sets it must keep its top-level code under a main guard:

.. code-block:: python

   from radiosim.api.simulator import Simulator

   if __name__ == "__main__":
       sim = Simulator.from_yaml("config_with_process_executor.yaml")
       sim.run()

Without the guard every worker starts the simulation again and the load fails
with ``SkyLoadAggregateError``. The ``radiosim`` command line is guarded, so
``executor: process`` works there.

What else changes ``provenance_sha256``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The date of a run and the name of its script do not enter
``provenance_sha256`` (``ipython.py`` apart, above). These launch conditions
do, on purpose, while ``scientific_sha256`` stays the same:

- the working directory, and how the path of the configuration document is
  spelled: ``config.yaml`` and ``/data/run/config.yaml`` are recorded as given;
- the pool the loaders ran in. Under ``auto``, a diffuse, synthetic or file
  source loads in a process pool from ``python -c``, a notebook or a package's
  ``__main__``, and in threads from a script, a ``python -m`` module or the
  ``radiosim`` command;
- the resolved ``execution.sky_loading.max_workers``. Left out, it is the
  smallest of the number of sources, the host's CPU count and 8, so it differs
  on a host with fewer CPUs than sources (up to 8). Set it to record the same
  value on every host.

To compare two runs, start both the same way from the same directory, or
compare ``scientific_sha256``.

Performance Considerations
--------------------------

- **Number of sources**: More sources = longer runtime
- **HEALPix resolution**: Higher nside = more pixels = slower
- **Flux limit**: Higher limit = fewer sources = faster

Whether a GPU helps depends on the size of the problem, for point sources and
HEALPix maps alike; :doc:`backends` has the one measured case. Benchmark your own
workload, report the actual backend and device, and compare numerical results
with NumPy.
