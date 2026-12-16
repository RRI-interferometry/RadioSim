Instrument Resolution
=====================

RadioSim resolves one instrument source into a canonical immutable
``Instrument``. That object owns telescope identity, Earth location, antenna
names and numbers, ENU positions, positive diameters, mounts, source metadata,
and a deterministic provenance snapshot.

Sources and formats
-------------------

``instrument.source`` is a discriminated union:

- ``layout_file`` accepts ``radiosim``, ``casa_loc``, ``measurement_set``,
  ``uvfits``, or ``mwa_metafits``;
- ``known_telescope`` accepts a registry name and ``offline`` or
  ``allow_network`` policy.

Local ``radiosim``, ``casa_loc``, and ``mwa_metafits`` sources require
``source.telescope_name`` and ``instrument.location``. Dataset sources can
provide embedded identity and location. An explicit matching value takes
precedence; a conflicting identity or location fails resolution, while both
source and explicit facts remain recorded in provenance. An explicit location
also becomes the origin of the dataset antennas' local ENU frame; 0.5 m away
from the embedded one, it changes 300 m and 400 m baselines by about 2e-5 m.

An ``mwa_metafits`` source also requires ``source.antenna_numbering``, which
names the TILEDATA column the antenna numbers come from; it has no default and
is rejected for every other format:

- ``tile``: the ``Tile`` column, the tile ID (pyuvdata's numbering; Phase II
  tile IDs reach past 1000);
- ``correlator_input``: the ``Antenna`` column, the 0-based correlator input;
- ``tile_rank``: the tiles numbered 1 to N in increasing ``Tile`` order (WODEN's
  numbering).

The tiles are read from the extension named ``TILEDATA``. A file with no
extension of that name, such as WODEN's copies of metafits 1088285600, is
read from HDU 1 when, and only when, HDU 1 is a binary table without an
``EXTNAME``: the extension pyuvdata's MWA reader, WODEN and PyFHD read by
position in every file. Each antenna's source record, which the instrument
snapshot keeps, then reads ``HDU 1 (no EXTNAME) row N`` instead of
``TILEDATA row N``. Any other file without ``TILEDATA`` is refused, and the
message says what HDU 1 is. WODEN's six copies load the same 128 tiles
(numbers, names, positions) as PyFHD's copy that names ``TILEDATA``, under
each numbering.

The antenna name is ``TileName`` whichever is chosen. Antennas, and so
baselines, are ordered by the chosen number, which need not be the order of the
other column. Per-antenna references by number, such as
``diameter_overrides``, use the chosen numbering. The value is recorded as
``antenna_numbering`` in the instrument snapshot's ``source`` block.

An ``mwa_metafits`` source requires ``source.tile_height`` as well, with no
default and rejected for every other format. It says what the TILEDATA
``Height`` column holds:

- ``height_code``: the MWA definition. ``Height`` includes the altitude of the
  array centre. A tile whose ``Height_Code`` is 1 stores its local Up plus
  377.8269 m; one whose ``Height_Code`` is 0 (the long-baseline tiles) stores
  its height above the WGS84 ellipsoid, and its Up is solved from that height,
  East and North, which brings in the curvature of the Earth (0.96 m at
  3.5 km from the centre). In a file without the column the tiles named
  ``LB...`` are the ellipsoidal ones, as in mwalib. Use it for files the MWA
  archive serves.
- ``local_up``: ``Height`` is the Up offset from the array centre, taken as it
  stands, as pyuvdata reads it. On a real file this puts every tile about 370 m
  above the array centre. The offset common to all tiles cancels in every
  baseline, but it enters written antenna positions and the troposphere's
  antenna heights. Use it for a file whose heights are already relative, or to
  reproduce pyuvdata's positions.

Under both, East, North and Up are about the MWA array centre, so
``instrument.location`` should be that centre. The value is recorded as
``tile_height`` next to ``antenna_numbering``.

``measurement_set`` and ``uvfits`` sources are read metadata-only through
pyuvdata. A Measurement Set is read with its single-channel spectral windows
included, so a file whose windows each hold one channel is a valid instrument
source. Every resolved site height, explicit or embedded, follows the
WGS84 ellipsoidal site-height rule described in :doc:`configuration`.

Global ``execution.offline`` is authoritative. A source that explicitly
requests network access is rejected under global offline mode. Offline
resolution uses an injected/local registry seam and does not enumerate or
download the live registry.

Site and antenna positions
--------------------------

An explicit ``instrument.location`` is the resolved site, number for number.
ENU positions from a local layout are used as written, about that site.

A dataset or known telescope stores antenna positions as ECEF vectors relative
to its own site. They are rotated into East, North and Up directly, never added
to the geocentric position of the site, so a 3 km vector keeps a precision of
about 1e-12 m. When an explicit location is given (it must lie within 1 m of
the embedded one), the antennas stay where they are on the Earth and their
positions are restated about the explicit site, along its own vertical. The
ENU components of a baseline then change by the tilt between the two verticals,
about 8e-8 of its length for a 0.5 m offset, while the baseline's ECEF vector
does not change.

Mounts
------

Datasets and known telescopes carry each antenna's mount. The ``radiosim``,
``casa_loc`` and ``mwa_metafits`` formats record none, so for them the
configuration may state it:

.. code-block:: yaml

   instrument:
     mount_type: alt-az          # every antenna
     mount_overrides:            # exceptions, by number or name
       - antenna: {kind: name, name: A7}
         mount_type: equatorial

The mounts are ``alt-az``, ``equatorial``, ``fixed``, ``alt-az+nasmyth-l`` and
``alt-az+nasmyth-r``. An override takes precedence over ``mount_type``; an
unknown or repeated antenna is refused. An antenna given no mount is
unspecified, which the solvers treat as ``fixed`` and the exports write as
unknown. Both fields are refused for a dataset or a known telescope.

Diameter precedence
-------------------

Resolution applies values in this order:

1. matching typed ``diameter_overrides``;
2. a positive diameter from the selected source;
3. ``default_diameter_m``.

Each override references an antenna with a tagged name or number. Resolution
rejects missing, ambiguous, duplicate, or contradictory references and fails
if any final diameter is absent or non-positive. Source and chosen values are
both represented in provenance.

Typed baseline selection
------------------------

``baseline_selection.correlations`` is ``all``, ``cross``, or ``auto``.
``length_filter`` is either typed ``targets`` with a tolerance or typed
inclusive ``ranges``. ``azimuth_ranges_deg`` contains axial ranges on
``[0, 180)`` and supports wrapped intervals. A baseline's axial azimuth is
``atan2(E, N)`` in degrees east of north folded into ``[0, 180)``; a baseline
and its reverse fold to the identical value, and a direction that would round
to exactly 180 degrees is reported as ``0.0``, the same axis. A window that
contains 0 (for example ``170`` to ``10``) therefore selects baselines lying
along the north-south axis from either side of north. The folded azimuth only
classifies baselines; it never changes a baseline vector, its sign,
conjugation, or ``uvw``. Selection returns immutable
canonical ``Baseline`` objects and a stable source-row map.

Lifecycle and public state
--------------------------

Construction resolves configuration and paths but does not load instrument,
backend, sky, output, or browser state. ``setup`` resolves and selects the
instrument first, then resolves receptors, Jones terms, and beams before it
creates the backend, solver adapter, observation, and sky state. A failed
instrument resolution publishes no partial public state; retry starts cleanly.
Later setup failures keep the already resolved canonical instrument available
for inspection and retry.

Before instrument resolution, ``instrument``, ``antennas``, and ``baselines``
raise ``RuntimeError``. Afterwards they return the exact immutable canonical
object and tuples. Solver adapters copy canonical values into fresh C-contiguous
``float64`` arrays and make every exposed array read-only.

Results and output
------------------

The immutable in-memory result exposes the exact canonical antenna and
selected-baseline tuples plus detached, JSON-safe instrument and beam
snapshots. After a successful run, ``Simulator.save`` publishes that result as
HDF5, summary JSON, Measurement Set, or UVFITS through the corresponding typed
``ResultFormat``. HDF5 is the reconstructable native result; summary JSON is a
bounded metadata view; Measurement Set and UVFITS are projected standard-format
exports. ``Simulator.plot`` publishes deterministic Bokeh result views into a
required explicit directory. Both methods raise ``ResultUnavailableError``
before side effects when no successful result has been published.

Direct CLI and config mode
--------------------------

Config mode accepts every supported typed source and baseline criterion from
YAML. The direct CLI intentionally exposes a local RadioSim layout, explicit
telescope name/location/diameter, correlation choice, and scientific runtime
controls. Use config mode for dataset sources, registry sources, per-antenna
overrides, mounts, or length/azimuth baseline filters.
