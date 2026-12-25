# Configuration and instrument migration

RadioSim is pre-v1.0. The current API replaces split instrument inputs with
one typed source and does not preserve compatibility aliases.

This guide is current for release 0.5.0. It is ordered by topic, not by
release; `docs/changelog.rst` says which release each change shipped in.

## Install name `pyradiosim`

- The distribution is `pyradiosim` (unreleased change after 0.5.0); keep
  `import radiosim` and the `radiosim` command. Replace `radiosim` with
  `pyradiosim` where a distribution is named: `pip install` and requirement
  lines, `importlib.metadata.version(...)`, and a `pypi-dependencies` entry.
  In a clone, run `pixi install` once so the environment's editable install
  is registered under the new name.

## The loader record does not name the starting script

- `provenance_sha256` changes once for a run started from a script, a `python -m`
  module or the `radiosim` command whose `auto` sky-loading policy fell back to
  threads (diffuse, synthetic and file sources). Re-record a stored digest of
  such a run. Cubes and `scientific_sha256` do not change.
- `LoaderExecutionRecord.degraded_reason` no longer contains the script's name;
  read it from the log (`radiosim.core.sky.operations.parallel`, level `INFO`).
- A script named `ipython.py` is the exception: Python's `multiprocessing` takes
  it for the IPython launcher, so it keeps the process pool and another digest.
- The working directory, the spelling of the document's path, the pool used and,
  when `max_workers` is left out (then up to 8) on a host with fewer CPUs than
  sky sources, the worker count still change `provenance_sha256`; see "Parallel Sky Loading" in
  `docs/user_guide/sky_models.rst`.

## m-mode gate `sci004_two_tier_direct.v6`

- `execution.mmode.deficit_tolerance` keeps its name and stays required. A
  number now bounds the published cube's error at every cell against the
  operational direct sum (`result.solver.direct_gate.accuracy_bound_jy`), and a
  run passes when the bound is within it; the error no longer has to halve from
  `lmax / 4` to `lmax`. A run `v5` refused for a slow fall may now pass, and one
  `v5` passed with an error above your tolerance is refused.
- `recorded_only` records the bound and refuses nothing on accuracy.
- Tiers 1a, 1b and 1c no longer refuse a run; read `tier_1a_pass`,
  `tier_1b_pass`, `tier_1c_pass` in the record.
- Gate record keys: added `operational_deficit_max_jy`, `accuracy_bound_jy`,
  `tier_1a_pass`, `tier_1b_pass`, `tier_1c_pass`, `tier_2_pass`; removed
  `deficit_resolved_limit_jy`. The solver constants `CONVERGENCE_FACTOR_FLOOR`
  and `DEFICIT_RESOLVED_FRACTION` and the helper `tier_one_a_passed` are gone.
  `evaluate_two_tier_gate` takes `operational_gauss128` and
  `operational_enclosure_error`.
- m-mode result files written with a `v5` gate record are refused when loaded:
  re-run the simulation.

## `execution_path` of a `rime` point solve

- A run whose point sources carry no Q, U or V records `execution_path:
  "scalar"` (it used to record `"polarized"`); its `scientific_sha256` changes.
  Code that branched on `"polarized"` for such runs should read the sky.

## JAX device: always named, and `device_index` for a GPU or TPU

- `get_backend("jax")` with no `device`, or `device=None`, raises
  `JAXDeviceRequiredError` (a `ValueError`). Write the device you mean:
  `get_backend("jax", device="cpu")`, or `device="runtime_default"` for what the
  bare call used to do (the JAX runtime's default device).
- `device="gpu"` / `"tpu"`, and `get_backend("gpu")` / `get_backend("tpu")`,
  need `device_index=`, the JAX id of the device (`cuda:0` is 0):
  `get_backend("gpu", device_index=0)`.
- `JAXBackend(...)` takes keyword-only `device` (required) and `device_index`;
  `JAXBackend(device=None)` becomes `JAXBackend(device="runtime_default")`. An
  unknown device name raises `JAXDeviceRequiredError` instead of
  `BackendNotAvailableError`.
- A document with `execution.jax.device: gpu` or `tpu` needs
  `execution.jax.device_index` (`--jax-device-index`,
  `SimulationOverrides(jax_device_index=...)`); validation refuses it otherwise
  (`jax_device_index_required`). `cpu` and `runtime_default` refuse an index
  (`jax_device_index_forbidden`). Documents with `cpu` or `runtime_default` need
  no change and keep their digests.

## PERF-001 benchmark records: a call size per bucket rule

- `radiosim.benchmarks.PERF001_TARGET_KERNEL_PAIRS` is gone. Read
  `PERF001_TARGET_KERNEL_PAIRS_BY_BUCKET_POLICY[policy]`: 131072 for
  `pow2_compiled_v1`, 65536 for `quarter_octave_compiled_v1` (JAX on a CPU).
- A record's production row names one of those two policies with its own call
  size, and its source counts follow that rule; compute them with
  `radiosim.core.source_bucketing.kernel_source_count`, not by rounding up to a
  power of two.
- A memory-scaling record's `policy_id` is `target_kernel_pairs_<target>_v1`
  for the target it ran at.
- `Simulator.get_memory_estimate()` passes the run's backend to the strategy;
  a custom strategy's `get_memory_estimate` must accept a `backend` keyword.

## A FITS beam block states `angular_interpolation`

`angular_interpolation` has no default any more. Add it to every `kind: fits`
block, in `shared_fits`, `per_antenna_fits` and `mixed` assignments:

```yaml
beams:
  mode: shared_fits
  beam:
    kind: fits
    path: beams/shared.beamfits
    angular_interpolation: bilinear   # or bicubic
```

`bilinear` is what a block without the field used to get, and gives the same
visibilities, `scientific_sha256` and `provenance_sha256` as before. A block
without it is refused at validation with a message naming both readings. When
comparing with pyuvsim, note that pyuvsim's default is bicubic
(`BeamList(spline_interp_opts=None)`); give it `{"kx": 1, "ky": 1}` to match
`bilinear`. See "Interpolation between the samples of a BeamFITS file" in
`docs/user_guide/beam_models.rst`.

## Rayleigh-Jeans factors take a required `dtype`

- `rayleigh_jeans_factor(frequency, solid_angle, *, dtype)` and
  `rayleigh_jeans_kelvin_per_jansky(frequency, solid_angle, *, dtype, scale=...)`
  need the dtype of the values the factor will multiply. Pass `np.float64` (or
  the values' dtype) for the old result: `float64` and narrower values get the
  same Python float as before; values wider than `float64` get the factor
  rounded once at their own width.

## Run ids and HDF5 schema `8.0.0`

- Results carry `run_id`, the id of the run that made them. HDF5 files move to
  schema `8.0.0` with the required root attribute `run_id`; `7.0.0` files are
  refused, so re-run the simulation to write an `8.0.0` file. The summary JSON
  moves to `1.5.0` (additive: `result.run_id`).
- Code that builds results by hand passes `run_id=` (a value from
  `radiosim.jobs.new_run_id()`) to `build_simulation_result` and
  `build_loaded_simulation_result`.
- Neither `scientific_sha256` nor `provenance_sha256` changes: the id is in
  neither fingerprint.
- Every CLI run now writes a status record outside its run directory (see the
  jobs guide); where `HOME` is unset or belongs to another user, pass
  `--runs-dir` or set `RADIOSIM_RUNS_DIR`, or the run is refused.

## Ionosphere geometry: antennas above the shell, and the check before a solve

- `jones.Z` with `antenna_geometry: per_antenna` refuses, at setup, an antenna
  whose offset puts it on or above the shell: its height is
  `sqrt(E^2 + N^2 + (6371 km + U)^2) - 6371 km`, so a layout of horizontal
  offsets with `U = 0` raises far antennas into the air (131 km at East
  1300 km). Give such antennas the `U` that follows the Earth's curvature, or
  raise `shell_height_km`. An IONEX map is not affected. `array_reference`
  refused such an antenna already, and still does.
- A `rime` run with an `array_reference_tolerance` is refused before it solves
  when any time sample breaks the tolerance or an elevation floor. Nothing to
  change in a document.
- The `jones.Z` bound is rounded outward by a few float64 roundings of the
  column (under 1e-13 TECU for a 10 TECU column in the documents measured), so
  a tolerance within that of the unrounded bound, including one copied from an
  earlier refusal, can now be refused. The shift is absolute, so relative to a
  small bound it is not small: 8.3e-6 of the bound for a 14.6 m pair under a
  10.0165 TECU column with a source at 89.99 deg, where the old refusal printed `4.27e-09` and a
  tolerance of `4.27e-09` is now refused.

## Earth-orientation record and HDF5 schema `7.0.0`

- Results carry `earth_orientation`, which says whether any read the run made
  of the pinned IERS table used a predicted UT1-UTC or polar-motion value. HDF5 files
  move to schema `7.0.0` with the required dataset
  `provenance/earth_orientation_json`; `6.0.0` files are refused, so re-run the
  simulation to write a `7.0.0` file. The summary JSON moves to `1.4.0`.
- Code that builds results by hand passes `earth_orientation=` to
  `build_simulation_result` and `build_loaded_simulation_result`: the record
  of the reads, from `radiosim.core.iers.EarthOrientationReads.record()` filled
  inside `recording_earth_orientation_reads`.
- Every `provenance_sha256` changes once. `scientific_sha256` does not change
  because of the record.
- m-mode: a turbulent `jones.Z` listed in `jones.Q.bandwidth_delay_terms` is
  now accepted where the truncation gate used to refuse it.

## m-mode: `Q` with delays that differ between feeds

An `execution.simulator: mmode` run whose `jones.Q.bandwidth_delay_terms`
lists `Kd` with unequal feeds, `Rc` or `X` used to drop `Q`'s bandwidth
smearing entirely. Its cube now carries it and agrees with `rime`; re-run any
such result. Every m-mode `scientific_sha256` moves once because the governed
m-mode sources changed; the cube of any other m-mode run is unchanged.

## What the fingerprints cover

- Every `scientific_sha256` changes once: `receptor_sha256` leaves out each
  receptor's `source` and `feed_array`, and an m-mode result's gate record (with
  `deficit_tolerance`) moved to `provenance_sha256`. Re-record any stored digest.
- `scientifically_equal` now holds between backends whose cubes agree.

## Per-antenna geometry and the pole of date

- `receptors.frame: az_za` and `ludwig3` need `receptors.antenna_geometry`, and
  `jones.T` and `jones.Z` each need `antenna_geometry`. Write `array_reference`
  to keep the earlier numbers (one parallactic angle, elevation and slant factor
  for the whole array) or `per_antenna` to take them at each antenna. A document
  without the field is refused with both readings named. With `frame: celestial`
  or no frame, `receptors.antenna_geometry` is refused.
- `array_reference` also needs `array_reference_tolerance`, the largest error of
  one antenna you accept from it: `{frame_angle_rad: ...}` on `receptors`,
  `{slant_delay_m: ...}` on `jones.T` (with `slant_opacity` when the block has an
  `opacity`) and `{slant_tec_tecu: ...}` on `jones.Z`. No value reproduces an
  earlier behaviour, because earlier releases did not check. The run is refused,
  before a `rime` solve and while it computes, when the largest possible error
  exceeds the value; the message gives the number. `per_antenna` takes no tolerance.
- `per_antenna` enters `receptor_sha256`. `array_reference` is the geometry there
  was before and leaves that digest as it was; the receptor snapshot names either,
  and the tolerance.
  `jones_sha256` covers the `T` and `Z` blocks as written, so it changes with the
  new field, and `scientific_sha256` with it, even where the visibilities do not.
- Every polarized result under `receptors.frame: celestial` moves at the 1e-7 to
  1e-6 level: North is now the direction of the Celestial Intermediate Pole, as
  in Astropy's `TETE`, not the Earth-fixed axis. Under `az_za`, `ludwig3` and
  full-efield beams the pole cancels.
- IONEX runs with more than one antenna position change; see the changelog.
- In code: `DirectionBatch` has `pole_altitude_rad` and `pole_azimuth_rad`, and
  `P` refuses a batch built without them. `ResolvedIonexTecModel` needs
  `reference_latitude_rad` and `reference_longitude_rad`, and its
  `slant_tec_tecu` needs `own_elevation`. `TroposphereJones`, `IonosphereJones`
  and `ParallacticAngleJones` take `local_frames`
  (`radiosim.core.jones.antenna_geometry.AntennaLocalFrames`); `None` is the
  array reference geometry. They also take `shared_geometry`
  (`SharedArrayGeometry`), which holds the tolerance; a term built with neither
  checks nothing.

## Full-efield BeamFITS files are interpolated in another basis

With `normalization: uvbeam_peak_common_v1` the response between the file's
samples changes. No document needs an edit. The stored azimuth and zenith-angle
components turn with azimuth; RadioSim now removes that turn before it
interpolates and puts it back afterwards. At the samples nothing changes beyond
rounding. Between them the change is of the size of the interpolation error and
largest on coarse azimuth grids: about 1.5e-4 of the peak response for crossed
dipoles near the zenith on a 2 degree azimuth grid, and 12% of the peak visibility
for a test file with 45 degree azimuth cells, whose error fell from 12.5% to 0.32%. `scientific_sha256` changes for every run with such a file. Scalar
(`normalization: peak`) files keep theirs.

`angular_interpolation: bicubic` is new for both kinds of file. The field is
now required, with no default (see "A FITS beam block states
`angular_interpolation`" above). See "Interpolation between the samples of a BeamFITS
file" in `docs/user_guide/beam_models.rst`.

## BeamFITS files with complex samples need `time_convention`

A `kind: fits` beam block whose file has any complex sample must state the sign
of the time dependence its phases follow, under `normalization: peak` as well as
`uvbeam_peak_common_v1`:

```yaml
beams:
  mode: shared_fits
  beam:
    kind: fits
    angular_interpolation: bilinear
    path: beams/shared.beamfits
    time_convention: exp_plus_i_omega_t   # or exp_minus_i_omega_t
```

- `exp_plus_i_omega_t` is what RadioSim used to assume without saying so: the
  samples are used as stored, and the visibilities do not change.
- `exp_minus_i_omega_t` conjugates the samples on load. If that is what your file
  holds, earlier results used the conjugate of its phases.

Without it such a file is refused with the new `BeamTimeConventionError`. A file
whose samples are all real needs nothing, and is refused if you state one. See
"Time convention of complex BeamFITS samples" in
`docs/user_guide/beam_models.rst`.

The value is recorded in the beam definition and the file record, so the
`scientific_sha256` and `provenance_sha256` of every run with a complex BeamFITS
file change, also where the visibilities do not. Documents with real files or
analytic beams keep theirs. Changes for code: `ResolvedFITSBeamDefinition` and
`BeamFileProvenance` have a last field `time_convention` (`None` when unstated),
and beam snapshots carry it when it is stated.

## More full-efield BeamFITS files

Under `normalization: uvbeam_peak_common_v1`, `file_normalization` also accepts
`solid_angle`; a file may hold its feeds in either order or hold one feed; and a
`single_feed` antenna may be assigned a full-efield file (it was refused). See
`docs/user_guide/configuration.rst`. These additions leave the fingerprints of
documents that loaded before alone (`time_convention` above does not). Changes
for code: `BeamFileProvenance.feed_array`,
`resolved_feed_array` and `data_shape[1]` have one entry for a one-feed file. The
feeds are recorded in the order `x, y` or `r, l` whatever order the file stores.

## Receptors that vary with frequency

`feeds` and `single_feed` accept lists for `orientation_deg` and
`ellipticity_deg` together with a `frequency_table` (`frequencies_hz`, a required
`interpolation`, an optional `outside_table`); see
`docs/user_guide/configuration.rst`. Documents without it keep all fingerprints.
Changes for code: `ResolvedFeedPair` and `ResolvedSingleFeed` have a `table`
field, and their `matrix()`, `row()` and `determinant_magnitude()` take
`frequency_hz`, required when the table is set (`determinant_magnitude()` without
it gives the smallest value over the table); `ResolvedReceptor.feed_table` names
it. A tabulated antenna's `feed_rotation_rad` and `feed_angle_rad` are NaN in
memory and in HDF5 and `None` in snapshots, so code that reads one orientation
per antenna must check `feed_table` first. New error
`ReceptorFrequencyTableError`; `mmode` refuses with code
`mmode_receptor_frequency_table`. `BeamSystem.response_key()` now differs between
squinted antennas whose general pairs or single feeds differ; the keys of ideal
pairs are unchanged.

## Synthetic sources

- **The same seed gives a different sky** in `poisson_confusion`,
  `extragalactic_point_sources` and the confusion layer of
  `realistic_foreground`. Nothing restores the old draws; re-run and replace
  stored results that depend on one. `test_sources` is unchanged.
- One seed is now enough for several bands or loaders. Seeds that differed only
  to avoid correlated draws can stay. Two regions of the same band still need
  two seeds.
- `poisson_confusion` with a wide `spectral_index_dist` needs
  `spectral_index_bounds: clip` (the old draw) or `truncate`, and
  `realistic_foreground` needs `confusion_spectral_index_bounds`.
- `test_sources` with a total polarized fraction above 1 is refused: lower
  `polarization_fraction` or `stokes_v_fraction`.

## Realistic foreground: the catalogue is cut at the map's frequency

- `realistic_foreground` beside `haslam`, or any template subtracted above a
  threshold, needs `bright_catalog_spectral_index_range: [lowest, highest]`,
  the source spectral indices the flux floor has to allow for. There is no
  default. It is refused beside a template with `source_subtraction: all`.
- `bright_catalog_flux_min_jy` is now how deep the catalogue is loaded and no
  longer where the layers meet. It must be at most the value the error message
  names for your range: 0.98 Jy for `gleam` beside `haslam` with a highest index
  of 1. The former 3.2943604304344283 Jy passes only for a range that ends at
  -0.7. A lower floor, refused before, is accepted.
- Every `realistic_foreground` map with a thresholded template changes.

## Point loaders

| Source | Before | Now |
| --- | --- | --- |
| `pyradiosky_file` without `flux_limit` | negative sources dropped | all kept; write `flux_limit: 0.0` to drop them |
| `pyradiosky_file`, one-channel `full` file | flat spectrum, or refused under `spectral_loss_policy: error` | its one sample, valid at that frequency only |
| `skyh5_multifile` fallback `spectral_index` | 0 | slope between the lowest and highest channel |
| `bbs` Gaussian whose row does not state `OrientationIsAbsolute` true | read at the source | needs `gaussian_shape_frame`: `source` (the old reading) or `phase_center` with `gaussian_phase_center_deg: [ra, dec]` |
| `nvss` under `size_upper_limits: half` or `limit` | two limits with an angle loaded as an ellipse | needs `limit_sizes_with_angle`: `ellipse` (the old reading) or `point` |
| `racs` cut by `max_rows` | silent, with a completeness band | a warning, a provenance note and no band |

A one-channel `full` file that a run observed at other frequencies was read as
flat. Save it with a `flat` or `spectral_index` spectral type to keep that.

## Gaussian source model

A `rime` run whose sky has a Gaussian source (a positive `major_arcsec`, for
example a catalogue loaded with `source_sizes: intrinsic` or a BBS file with
`GAUSSIAN` rows) is refused at setup until the document says how to evaluate it:

```yaml
visibility:
  gaussian_source_model: flat_envelope   # what every earlier release computed
```

`sphere_exact` is the other reading; see "Gaussian source morphology" in
`docs/user_guide/sky_models.rst`. With `flat_envelope` the cube and
`scientific_sha256` are unchanged, and `provenance_sha256` moves because the
resolved configuration now carries the field. A document whose sky has no
Gaussian source need not set it and keeps both fingerprints. In code,
`calculate_visibility(...)` raises `ValueError` for a catalogue with a Gaussian
row and no `gaussian_source_model`.

## HEALPix pixel measure

Every document with `visibility.sky_representation: healpix_map` or `hybrid`
needs one new line, and is refused without it
(`healpix_pixel_measure_required`). This holds for `execution.simulator: mmode`
too, which accepts only `catalogue_flux`; it used to take an omitted field as
`catalogue_flux` without saying so:

```yaml
visibility:
  sky_representation: healpix_map
  healpix_pixel_measure: catalogue_flux   # what every earlier release computed
```

`apparent_brightness` is the other reading; see "What a pixel keeps when it
moves" in `docs/user_guide/configuration.rst`. With `catalogue_flux` the cube
and `scientific_sha256` are unchanged, and `provenance_sha256` moves because the
resolved configuration now carries the field. A `point_sources` document must
not set it and keeps both fingerprints. In code,
`calculate_visibility_healpix(...)` requires the keyword `pixel_measure`, and
`SkySolveRequest` and `core.hybrid.solve_sky` carry `healpix_pixel_measure`.
`radiosim simulate --sky-model gsm` requires `--healpix-pixel-measure`.

## m-mode: frame model v2, a required deficit tolerance, stored gate record

- `execution.mmode.frame_model` must be `radiosim.frozen-cirs-rigid-era.v2`.
  `v1` is refused.
- `execution.mmode.deficit_tolerance` is required: the largest difference from the
  direct sum the truncation gate may accept, as a fraction of the largest direct
  visibility (for example `0.01`), or `recorded_only` to accept any converging
  difference, which is what earlier versions did. A sky with rising and setting
  sources needs several per cent at a small `lmax`.
- Every m-mode cube and `scientific_sha256` changes. Circumpolar skies move by what
  used to be the unresolved horizon step, one to ten per cent on the test fixture.
- The gate record (`sci004_two_tier_direct.v5`) is the last key, `direct_gate`, of the
  m-mode solver snapshot and is written to result files. It gains
  `quadrature_shell_max_limit_jy`, `reference_max_jy`, `deficit_resolved_limit_jy` and
  `deficit_tolerance`. HDF5 files of earlier m-mode runs are refused; re-run them.
- `result.backend.actual_backend` of an m-mode run names the selected backend, which
  now runs the dense stages.
- `execution.mmode.working_memory_bytes` below one transfer block is refused at
  `run()`.

## Time grid: exact start time and a required exposure rule

- Every UTC-interval `obs_time` needs `exposure_rule: full_cadence` (the
  earlier grid: every sample one cadence wide, the last possibly running past
  the end of the observation) or `exposure_rule: clip_last` (the last sample
  ends at the end of the observation). A document without it is refused with
  both readings named. `Simulator.from_parameters(...)` takes
  `exposure_rule=...` and `radiosim simulate` takes `--exposure-rule`; both are
  required.
- `build_observation_time_grid(...)` takes a required `exposure_rule`, and
  `ObservationTimeGrid` has a new `exposure_rule` field, which the HDF5
  time-grid snapshot carries; files written before it are refused.
- `start_time` must be an ISO-8601 UTC calendar timestamp
  (`YYYY-MM-DD[Thh:mm[:ss[.fff...]]]`, optional `Z` or `+hh:mm`). Year-day
  starts, which used to be accepted, are refused: write
  `2025:032:06:00:00` as `2025-02-01T06:00:00`. `J`-epoch starts are refused
  too; astropy reads `J2025.0` as TT, not UTC. Sub-millisecond digits are no longer
  dropped, so `start_time_iso` and the first centre can differ from earlier
  results by up to 0.5 ms. An `mmode` run refuses a start finer than a
  millisecond (`mmode_start_time_resolution`): round it yourself, or use
  `rime`.
- Sample centres are the correctly rounded two-part Julian dates of the exact
  instants, so `utc_jd1` / `utc_jd2` and every `scientific_sha256` may differ
  from earlier results by a few picoseconds' worth of rounding even where the
  visibilities do not.
- The JSON summary's `observation.first_center_iso_utc` and
  `last_center_iso_utc` have nine fractional digits instead of three, and the
  new `observation.start_time_iso_utc` is the exact start.

## Export geometry: files from earlier builds are refused

The projection of a UVFITS or Measurement Set export now computes its own `uvw`,
sidereal times and phasing at the two-part UTC sample times. The `transformation`
in the `RADIOSIM_PROJECTION_JSON=` record names it:

- zenith drift:
  `radiosim-conj-times-exp-plus-2pi-i-b_up-minus-w+astropy-zenith-icrs+exact-frame-north-uvw+two-part-utc.v3`
- tracked:
  `radiosim-conj+radiosim-tracked-centre+exact-frame-north-uvw+two-part-utc.v2`

RadioSim's readers refuse the earlier identities, so write the export again.
The `visibility_convention=` HISTORY line ends in
`from_radiosim=conj(V_radiosim)*exp(+2j*pi*(w_up-w)*nu/c)` for a zenith-drift file
and `from_radiosim=conj(V_radiosim)` for a tracked one. The convention of the
stored data has not changed.

## Measurement Set antenna rows

`ANTENNA1`, `ANTENNA2` and the `ANTENNA` and `FEED` rows of an exported
Measurement Set now count 0 to N-1 in order of antenna number. A script that
used them as the layout's numbers needs the `ANTENNA` table keyword
`radiosim_antenna_numbers` (present when the numbers are not 0 to N-1), the
antenna `NAME`, or `read_measurement_set`, which returns the layout's numbers.

## HEALPix runs state their pixel-sum accuracy

Add `pixel_sum_accuracy` to every document with `sky_representation: healpix_map` or
`hybrid`:

```yaml
visibility:
  sky_representation: healpix_map
  pixel_sum_accuracy: 0.01
```

- `0.01` keeps the advice of the previous version. It is a fraction of the
  autocorrelation, from 0.001 to 0.1. A smaller value asks for a finer map in the
  warning; it does not change the map or the visibilities.
- Leave it out with `point_sources`, where it is refused.
- `radiosim simulate --sky-model gsm` needs `--pixel-sum-accuracy`.
- `provenance_sha256` of these runs changes. `scientific_sha256` does not.

## Sky containers: units, checks and float64 columns

- A `HealpixData` map given with `i_unit="Jy/sr"` keeps its intensity under a
  `brightness_conversion="planck"` model. Regenerate results made from such a
  map under `planck`: they were too faint. A `planck` model now refuses a
  `Jy/sr` map with a zero or negative pixel when it is built, not in the solver.
- `ref_freq` and `rotation_measure` are float64 in every sky container.
  Code that compared their dtype with the flux dtype must change, and `single`
  and `mixed` results change slightly for tabulated, re-anchored or rasterized
  catalogues.
- Densify a model with `sky.to_dense()`. `sky.replace(healpix=sky.healpix.to_dense())`
  still works, except for a map with native polarization evidence.
- `materialize_healpix_model()` refuses a model that already holds a HEALPix
  map. Use `prepare_sky_model([sky], representation="healpix_map", ...)` to add
  the sources to that map, or `sky.replace(healpix=None)` to convert the sources
  alone.
- `compute_linear_polarization(sky, frequency=...)` evaluates point sources at
  that frequency. For the old reference values, omit `frequency`. Pass
  `payload="healpix"` or `payload="point"` for a model that holds both.
- `derive_beam_sampling_requirement(...)` needs `accuracy=` (1e-3 to 1e-1; a run uses
  `visibility.pixel_sum_accuracy`). `BeamSamplingRequirement.safety_factor` is gone:
  `pixel_limit_rad` is the smallest of three limits and `limiting_condition` names
  it. `product_feature_scale_rad` is twice its old value for analytic beams.
- A `memmap_path` directory keeps the maps of every model written to it, so
  delete files you no longer need.
- `healpix_map_to_point_arrays()` needs `freq_index` or
  `observation_frequencies` when Q, U or V maps are given.

## Removed dead modules and members

- `radiosim.io.readers` (`read_hdf5_file`, `print_attributes`,
  `print_contents`) is removed. To inspect a result file, load it with
  `radiosim.io.hdf5.load_result_hdf5`, or browse it with `h5py` or `h5ls`.
- `radiosim.utils.validation` (`validate_antenna_positions`,
  `validate_frequencies`, `validate_stokes_parameters`) is removed. Inputs are
  validated by the typed config models and the sky containers; the collector
  of every configuration error is `radiosim.io.config.collect_config_issues`.
- `VisibilitySimulator.validate_inputs` is removed; inputs are checked during
  `Simulator.setup()` and by each solver's `solve()`.
- `JonesTerm.is_baseline_dependent` is removed. Baseline-dependent effects are
  `JonesBaselineTerm` subclasses (`M`, `Q`), never chain terms.
- `JonesChain.remove_term`, `JonesChain.has_term` and
  `JonesChain.get_enabled_effects` are removed. Use `chain.get_term(name) is
  not None` for `has_term`, and `chain.get_config()["terms"]` for the per-term
  properties.
- `JAXBackend.jit`, `JAXBackend.grad` and `JAXBackend.vmap` are removed. Use
  `backend.compile(func)` for compilation, or call `jax.grad` / `jax.vmap`
  directly.
- `JonesBaselineTerm.term_status` is abstract; a subclass must define it.
- `result.backend.compilation_used` now means the compiled kernel was called
  during the solve, and an `mmode` result's `actual_precision` is the float64
  precision the pipeline computed at. Both change `provenance_sha256`, not
  `scientific_sha256`; a stored provenance digest of such a run does not match
  a rerun.
- `Simulator.get_memory_estimate()` passes the run's precision to the strategy
  and returns `precision_factor: 1.0`; a custom strategy's
  `get_memory_estimate` must accept a `precision` keyword.

## Gain and closure-error validation

- `jones.G.amplitude_error` (array-wide and per feed) must be greater than
  `-1`. Write a sign as `phase_error_rad: 3.141592653589793`.
- A `G` time model, scatter draw, fluctuation sample or elevation gain that
  reaches zero or below over the run is refused at setup.
- `jones.M` on an autocorrelation must be Hermitian positive semidefinite. A
  non-Hermitian array-wide `matrix` now needs a Hermitian `per_baseline`
  entry for each autocorrelation, or a selection without autocorrelations.
- `jones.G.table` needs `unused_antennas: ignore` (the old behaviour) or
  `refuse`.
- `G` time-model documents and gain-process runs at 26 or more antennas get
  new `scientific_sha256` values (measured cube changes up to 1.2e-8 relative).

## Single-feed antennas

`receptors.default` and `receptors.overrides[]` accept a `single_feed` block
(`label`, `handedness`, `orientation_deg`, `ellipticity_deg`, all required);
see `docs/user_guide/configuration.rst`. Documents without it keep all
fingerprints. Changes for code: `ResolvedReceptor` has a new `single_feed` field,
and for such an antenna `feed_array` and `feed_angle_rad` have one entry;
`ResolvedReceptorSet` has `has_single_feed` and `correlation_presence()`;
`ReceptorOverrideApplication` has `single_feed_applied`. Results of runs with a
single feed carry NaN, `flags=True` and `weights=0` at absent products, so code
that assumed every flag `False` or every value finite must read `flags`. New
error `SingleFeedTermError`; `mmode` refuses with code `mmode_single_feed`. An
empty override's error message now also names `single_feed`. A general-pair
result's `scientific_sha256` changed (its ellipses are now part of the receptor
projection and of a new HDF5 dataset `receptors/feed_geometry_json`).

## General receptor feed pairs

`receptors.default` and `receptors.overrides[]` accept a `feeds` block (labels,
a required `handedness`, two feed ellipses) as an alternative to `basis` and
`feed_rotation_deg`; see `docs/user_guide/configuration.rst`. Documents without
it keep all fingerprints. Changes for code: `ResolvedReceptor` has a new
`feed_pair` field (`None` for an ideal pair) and `ReceptorOverrideApplication`
a new `feeds_applied` field; `UnsupportedFeedGeometryError` is now raised (full-efield
beams, `mmode`, pyuvdata exports with a general pair) and has a new sibling
`DegenerateFeedPairError`; `ReceptorConfigJones.is_unitary()` can return
`False`. An empty override's error message now also names `feeds`.

## Offset dual reflectors (row 30)

Nothing breaks: `beams.model.kind: offset_dual_reflector` is new and existing
documents are unchanged. Two earlier workarounds have a direct form now:

- A compensated (Mizuguchi-Dragone) pair, which `offset_reflector` rejects as the
  identity, is an `offset_dual_reflector` with
  `compensation: {kind: mizuguchi_dragone, ...}`.
- A shaped dish approximated by a `circular_aperture` taper can state its optics
  and the same distribution under `shaping`. `edge_taper_db` there is the power
  at the rim, the same number as a `gaussian` taper's `edge_taper_db` when
  `uniform_radius_fraction` is 0.

Beams computed by a physical-optics or full-wave solver still come in as BeamFITS
files; the beam guide says when that is needed.

## Analytic beam numerics (row 62)

- `open_waveguide` and `dipole_ground_plane` illuminations need `form`, with no
  default. To keep the earlier response, write `form: geometric_mean_te10_v1`
  (waveguide) or `form: e_plane_element_v1` (dipole). The published forms are
  `te10_ground_plane_bor1_v1`, which also needs `narrow_wall_over_lambda` (the
  E-plane width in wavelengths; `b_over_lambda` stays the broad wall), and
  `short_dipole_bor1_v1`.
- `ResolvedNumericalIlluminationBeamModel` has no `n_radial` field; construct
  it as `(kind, illumination, reflector)`.
- `ResolvedOpenWaveguideIllumination` takes `form` and
  `narrow_wall_over_lambda` after `pattern`;
  `ResolvedDipoleGroundPlaneIllumination` takes `form` after `pattern`.
- `compute_hpbw_numerical` raises `ValueError` instead of returning
  `2 * search_range_rad` when the pattern never falls to half power, and when
  its peak is not on boresight; widen `search_range_rad` for wide beams.
- Analytic-beam visibilities change at the last bits (at most 6.7e-15 of the
  cube peak on the pinned workloads) because `sin(theta)` is now `cos(alt)`.

## Tracked phase centre

A document can now carry `visibility.phase_center` (see
`docs/user_guide/configuration.rst`). Without it a run phases to the fixed
zenith as before and keeps both fingerprints. Changes visible to code:

- `SimulationResult.phase_center` and `LoadedSimulationResult.phase_center` are
  a `PhaseCenter` or a `TrackedPhaseCenter`. `build_simulation_result` and
  `build_loaded_simulation_result` refuse a centre that the solver record's
  `convention` does not name (`radiosim.rime-zenith-drift.v1` or
  `radiosim.rime-tracked-phase-center.v1`); the m-mode arm takes only
  `PhaseCenter`.
- `SkySolveRequest` has a `phase_center` field (`None` for zenith drift);
  `calculate_visibility`, `calculate_visibility_healpix`,
  `RIMESimulator.calculate_visibilities` and `core.hybrid.solve_sky` take
  `phase_center=`; `geometric_phase` and `evaluate_baseline_factors` take
  `phase_center_enu=`. All default to the zenith-drift behaviour.
- `ProjectedPhaseCenter.frame` may be `fk5`, and a tracked export records
  `transformation` `TRACKED_PROJECTION_TRANSFORMATION`.
- The Measurement Set reader reports a `J2000` `PHASE_DIR` reference as
  catalogue frame `fk5` (it reported `icrs`).
- A tracked HDF5 file has a different `phase_center/` dataset set; older
  readers reject it as an allowlist mismatch.

## Unseeded random sky sources and nested flux options

A document whose `test_sources` (`distribution: random`), `poisson_confusion`,
`extragalactic_point_sources` or `realistic_foreground` (with
`confusion_flux_range_jy`) source has no `seed` is now refused. Give the source
a `seed`, or set `sky_model.unseeded_random_sources: draw_and_record` to keep
drawing one from OS entropy; the drawn seed is then written into the result's
resolved configuration (`sky_model.sources[i].options.seed`).

Under `sky_model.flux_unit: mJy` or `uJy`, `flux_limit`, `flux_min` and
`flux_max` inside `bright_catalog_kwargs` and `diffuse_kwargs` are now scaled to
Jy like the same names at the top level of a source. A document that wrote them
in Jy under another `flux_unit` must write them in that unit.

`calculate_visibility_healpix(..., output_units="K.sr")` with polarized maps and
`include_polarization=True` now raises; ask for `Jy`, or turn polarization off
for a Stokes-I `K.sr` cube.

## Q time-smearing fringe rate

`SmearingFactorJones(...)` takes the whole geodetic site (`longitude_rad`,
`latitude_rad`, `height_m`) and evaluates the sky's apparent motion for each
sample at construction, under the pinned IERS table, so its sample times must lie
inside that table. `EARTH_ROTATION_RAD_PER_S` is gone; the motion comes from
`radiosim.core.jones.baseline_errors.apparent_sky_motion_enu`. Cubes with
`jones.Q.time_smearing: true` change (see the changelog).

## Q bandwidth smearing and delay terms

A document with `jones.Q.bandwidth_smearing: true` and a delay in `Kd`, `X`,
`Rc`, `T` or `Z` must now set `jones.Q.bandwidth_delay_terms`. Write `[]` for the
earlier behaviour, where only the geometric delay smears the channel, or list
those of `Rc`, `Kd`, `X`, `T` and `Z` whose delay acts before the signal is
channelized.
`SmearingFactorJones(...)` requires `non_geometric_delays`; pass `None` for the
earlier behaviour.

With `Rc`, `X` or a `Kd` whose two feeds differ in the list, `Q` has one factor
per product of two native feeds and no single envelope. Code that calls the term
itself then uses `compute_feed_smearing` and `compute_time_envelope`;
`compute_baseline_factor` raises. `baseline_contraction` and the kernel take the
result as an optional seventh argument, `feed_smearing`, and expect antenna
chains without `H`.

## FITS image axes and coverage

- A `fits_image` cube with a velocity or wavelength axis has real channel
  frequencies now. Drop any `image_spectrum` that made it load before, and ask
  for frequencies that are its planes, or set `frequency_resampling`.
- Such a cube needs `RESTFRQ` or `RESTWAV` for a velocity axis, and `VELREF`
  for the AIPS spelling `VELO-xxx`. A third axis named `CHANNEL`, or not named,
  is refused when it has more than one plane.
- A one-plane image whose `STOKES` code is 2, 3 or 4 loads as Q, U or V, not I.
  Q and U need `polarization_reference`.
- A patch image has `sky_coverage` `partial_sky` and a footprint. Code that
  relied on `full_sky` can pass `provenance`.

## Network checks and offline data

- `execution.offline: true` no longer refuses `diffuse_sky` and `pysm3`
  sources: they read astropy's download cache and raise
  `CachedDataUnavailableError` (a `ConnectionError`) for a file that is not
  there. To prepare an offline machine, run the same sources once online.
- `require_service(..., strict=False)` returns under the offline policy
  instead of raising. Third-party code that downloads through
  `astropy.utils.data` must then run inside
  `radiosim.utils.network.third_party_data_policy()`.
- `get_network_status(offline, hosts)` probes exactly the hosts it is given;
  `get_required_hosts()` lists those of a set of sources. Without hosts
  `NetworkStatus.internet` is `None`, and `is_online` is `False`.
- The probes no longer ask 8.8.8.8, so `internet` means "a probed service host
  answered", and `radiosim status` lists services only.

## Booleans and numbers in a configuration

A boolean is no longer read as a number, and a number or text is no longer
read as a boolean, in any configuration field (`radiosim.io.model_base`).

- A number field that held `true`, `yes`, `on`, `false`, `no` or `off` (YAML
  1.1 booleans, any case) was read as `1` or `0`. It is now refused; write the
  number. This includes list, tuple, dict and union positions and every sky
  loader option, and in Python `True`, `False` and `numpy.bool_`.
- In Python, the same holds for the `region` radii and centres, the
  `subtract_bright_sources` arguments `inpaint_lmax` and
  `inpaint_max_iterations`, and the VizieR loader arguments `max_rows`,
  `coverage_noise_ratio` and `winner_noise_ratio`. Other loader-function
  arguments called directly from Python keep their own checks.
- A boolean field that held `1`, `0`, `1.0`, `"true"`, `"yes"` or `"off"` is
  now refused; write `true` or `false`.
- Numeric strings keep their meaning: a field that accepted `"1e8"` (a YAML
  float without a decimal point is a string) still does.

## Instrument resolution: tile heights, mounts and exact sites

- An `mwa_metafits` source requires `tile_height`, with no default. Write
  `tile_height: local_up` to keep the earlier positions, which took the
  `Height` column as the Up offset. Write `tile_height: height_code` for a file
  from the MWA archive: `Height` includes the 377.8269 m altitude of the array
  centre, or is an ellipsoidal height for the long-baseline tiles. Baselines
  between tiles with `Height_Code` 1 are the same under both, to rounding.
- A resolved explicit location now equals the configured one. It used to come
  back from geocentric coordinates with the height changed by up to about
  2e-9 m, so `instrument_sha256` and `scientific_sha256` can differ from
  earlier results where the visibilities do not.
- Antenna positions from Measurement Sets, UVFITS files and known telescopes
  change by up to about 1e-9 m, towards the exact value.
- `resolve_instrument(...)` and `resolve_instrument_source(...)` no longer take
  `enu_from_ecef`, and `radiosim.core.instrument_resolution.EcefToEnu` is gone:
  RadioSim rotates the relative vectors itself.
- `get_location_and_time()` without arguments returns the site pyuvdata's
  registry holds for HERA (-30.72152612068925, 21.42830382686301, 1051.69 m);
  it returned a site 21.3 m higher. Pass the three values to keep another site.
  `radiosim init` writes the same height, 1051.69 m, into its template.
- A local layout can state its mounts with `instrument.mount_type` and
  `instrument.mount_overrides`.

## Azimuth at a pole and near the zenith

`radiosim.utils.coordinates.radec_to_za_az` returns a defined azimuth at a site
on a pole (`ra - zenith_ra` at the south pole, `180 deg - (ra - zenith_ra)` at
the north pole) and the true azimuth for directions within 1e-6 rad of the
zenith, where it returned 0; only the exact zenith still has azimuth 0.
`radiosim.core.jones.beam.compute_beam_power_on_radec_grid` passes the same
azimuths to its beam function. No call changes.

## Thermal noise

A document can now carry a `noise:` section; see
`docs/user_guide/thermal_noise.rst`. A document without it runs as before and
keeps both fingerprints. With it:

- `SimulationResult.visibilities` is the noisy cube. The noiseless cube is
  `noiseless_visibilities` when `noise.store_noiseless` is true, and the noise
  record's `noiseless_scientific_sha256` names it either way.
- `SimulationResult` and `LoadedSimulationResult` have three new attributes on
  every result: `noise` (empty without noise), `noise_sigma` and
  `noiseless_visibilities` (both `None` without noise). Code that built these
  classes field by field must pass them; `build_simulation_result` takes an
  optional `noise` stage and `build_loaded_simulation_result` takes
  `noise_snapshot`, `noise_sigma` and `noiseless_visibilities`.
- `weights` keep meaning a sample count. A UVFITS or Measurement Set export of a
  noisy result writes weights by `noise.weights_export`: `sample_count`, or
  `inverse_variance` (`1/sigma_part^2` of the file's own visibilities, with
  `sigma_part` the sigma of one real or imaginary part). A noisy Measurement
  Set always has `SIGMA_SPECTRUM` and `SIGMA` from `sigma_part`, where pyuvdata
  alone would write `WEIGHT**-0.5`. `StandardVisibilityData` has a new
  `weights_meaning` field, and the readers return inverse-variance weights in
  the `sum` convention.
- `noise.model` takes `baseline_covariance` and `array_covariance` next to
  `independent`. A document with `independent` keeps its noise, sigma and both
  fingerprints. A record of the two new models carries an extra `covariance`
  key, which earlier readers refuse. In Python, `resolve_receiver` takes
  `output_transforms` and `build_noise_plan` takes `internal_coherences`; both
  are for the new models only.
- `noise.generator` takes `oskar.philox4x32-10.box-muller.v1` next to
  `radiosim.philox4x32-10.box-muller.v1`, with `noise.autocorrelations` values
  `oskar_noise_and_bias` and `oskar_noise_only`. A document that names RadioSim's
  generator is unchanged. In Python, `build_noise_plan` takes `frequencies_hz`,
  which the OSKAR generator requires.
- A noisy HDF5 file has a `noise/` group. Older readers reject it as an
  allowlist mismatch.

## m-mode: HEALPix and hybrid skies, every point spectrum, `mmax` below `2 * quadrature_nside`

- `mmode_public_components` and `mmode_public_spectrum` are removed. An
  `execution.simulator: mmode` run now integrates `healpix_map` and `hybrid`
  skies and sampled, log-polynomial and ordinary-polynomial point spectra. A
  run the frame certificate or the truncation gate cannot certify still fails
  with `MModeFrameCertificateFailed` or `MModeTruncationGateFailed`; a sky that
  reaches the horizon usually does (see `docs/user_guide/configuration.rst`).
- New config rule `mmode_quadrature_azimuth`: `execution.mmode.mmax` must be
  less than `2 * execution.mmode.quadrature_nside`. A document with
  `lmax = mmax = 2 * quadrature_nside` (for example 16, 16 and 8) is refused;
  lower `mmax` by one or double `quadrature_nside`. The derived `qcheck` is now
  `next_power_of_two(max(2 * quadrature_nside, lcheck // 2 + 1))`.
- `mmode_m1_scalar_only` and `MModeSimulator.validate_scalar_sky_payload` are
  removed; nothing called them.
- The public coefficient functions of `radiosim.core.mmode.sky` take
  `tangent_frame=MMODE_EXPANSION_TANGENT_FRAME` for a payload with `Q` or `U`,
  and refuse a canonical `icrs` or `galactic` block: `Q` and `U` must already be
  stated in the expansion frame's basis.
- `build_direction_ledger` no longer takes `native_solid_angle`: a pixel row
  carries its flux density in Jy with weight one.
- Every m-mode `scientific_sha256` changes (the governed sources changed);
  regenerate persisted m-mode fingerprints.

## m-mode: Jones terms, squint, pointing and internal noise solves

- An `execution.simulator: mmode` run takes every Jones term that is fixed to the
  antennas or to the ground, `beams.squint` and `beams.pointing`. The codes
  `mmode_public_beam`, `mmode_noise_internal_autocorrelations` and
  `mmode_noise_internal_baselines` are removed, and `mmode_phase_center` is
  raised for a tracked phase centre only.
- `mmode_public_jones` no longer covers the whole `jones:` section. A term that
  moves is refused by its own code: `mmode_static_gain` (now also for a
  per-antenna time model and a fluctuation at config time, and for a gain table
  with a time axis at setup), `mmode_time_smearing`, `mmode_ionosphere_drift`,
  `mmode_ionosphere_ionex`, `mmode_ionosphere_field_epoch`. New refusal:
  `mmode_troposphere_horizon`.
- A static `turbulent` screen runs; only a drifting one is refused. Its
  fluctuation is integrated along each source's track, which is slow: set
  `execution.solver.workers`, and keep the sky to a few sources. The frame
  certificate refuses a screen too strong for the frozen frame.
- Runs with `T`, `Z`, squint or a pointing offset need a finer transfer grid than
  a plain run (`quadrature_nside: 16` where 8 was enough on the test fixture).
- `section6_kernel` takes `term_time_mjd`, and `KernelContext` has the fields
  `chain_matrices`, `sky_terms`, `baseline_terms`, `baseline_numbers`,
  `displaced_beams` and `elevation_floor_sine`.
- `T` is continued below the lowest source by its mapping function
  (`continued_mapping_sine`), not by the fold of the direction, and
  `KernelContext` has the field `mapping_order`. Skies down to about 20 degrees
  pass the gate with `lmax` 24 and `quadrature_nside` 32 on the test fixture.
- Every m-mode `scientific_sha256` changes (the governed sources changed);
  a run without any of these inputs keeps its cube byte for byte on the four
  characterized families.

## Catalogue positions, LoTSS sizes and NVSS polarization

Three more conventions of a VizieR catalogue load are stated, with no default.
The fields go where `flux_quantity` goes: on a `gleam`, `mals` or `lotss`
source, in `options` of the other kinds, in `bright_catalog_kwargs` of a
`realistic_foreground` source, and as a keyword of the loader.

| Field | Where | Former behaviour | State to keep it |
|---|---|---|---|
| `position_frame` | every VizieR catalogue but 3C | J2000 positions read as ICRS | `icrs` (`fk5` rotates them to ICRS) |
| `source_sizes` | LoTSS | points | `none` (`intrinsic` loads `DCMaj`, `DCMin`, `DCPA`) |
| `linear_polarization` | NVSS | unpolarized | `none` (`catalogue` loads Q and U) |

`VizierCatalogEntry.coord_frame` is now `position_frames`, the frames a load may
read the table in, as is the `coord_frame` key of
`get_point_catalog_metadata()`.

## Troposphere (`jones.T`)

The `T` term now computes its delays from surface weather carried to each
antenna's own height, and its opacity per channel. A document without `jones.T`
is unaffected (same cube bytes and both fingerprints). A document with it must
be rewritten; the old fields are refused, not ignored.

| Old | New |
| --- | --- |
| `zenith_delay: {kind: saastamoinen, surface_pressure_hpa: P, zenith_wet_delay_m: W}` | `zenith_delay: {kind: saastamoinen, wet_model: explicit, zenith_wet_delay_m: W}` plus `surface_meteorology: {pressure_hpa: P, temperature_k, relative_humidity_percent, saturation_vapour_pressure, temperature_lapse_rate_k_per_km}` and `geoid_undulation_m` |
| (no wet model) | `wet_model: saastamoinen`: Saastamoinen's wet delay from the weather |
| `surface_pressure_hpa` defaulting to 1013.25 | `surface_meteorology.pressure_hpa`, required, the total barometric pressure at the reference position |
| `opacity: {zenith_opacity: t}` (one value at every channel, airmass `1/sin(el)`) | `opacity: {model: per_channel, zenith_opacity: [t, t, ...], mapping_component: hydrostatic \| wet}` (one value per channel), or `opacity: {model: itu_r_p676_12_annex2, water_vapour: surface_density \| integrated_water_vapour}` (1-350 GHz) |
| `mapping_function: niell` with no height reference | add `geoid_undulation_m` (`0` keeps reading ellipsoidal heights as heights above sea level) |

Results change for every document that keeps `T`:

- The pressure is reduced to each antenna's height by the barometric formula,
  so the Saastamoinen dry delay falls by about 27 mm per 100 m of height
  instead of rising by 0.065 mm. The configured pressure was previously applied
  at every height.
- Each antenna's height is its own WGS84 ellipsoidal height, not the site
  height plus its Up offset (they differ by 0.078 m at 1 km and 7.8 m at 10 km
  from the reference position), minus `geoid_undulation_m` wherever a height
  above sea level is read.
- The opacity is carried to the slant path by the configured mapping function:
  under `niell` the airmass at 10 degrees is 5.556 (hydrostatic) or 5.657 (wet)
  instead of 5.759, so the same zenith opacity attenuates less at low
  elevation. Under `simple` the opacity factor is unchanged.
- `TroposphereJones` takes `orthometric_heights_m` and an `opacity`
  (`ZenithOpacityTable`) instead of `heights_m` and `zenith_opacity`, and
  `opacity_attenuation()` takes the antenna row, the channel and the time.

## Public construction

Use `Simulator.from_yaml(path)`, `from_config(model, base_dir=...)`,
`from_mapping(mapping, base_dir=...)`, or typed parameter construction:

```python
from radiosim import Simulator

simulator = Simulator.from_parameters(
    instrument=instrument,
    baseline_selection=baseline_selection,
    channel_frequencies_hz=(100_000_000.0, 101_500_000.0),
    channel_widths_hz=(1_000_000.0, 1_000_000.0),
    start_time="2025-01-01T00:00:00",
    sky_model=sky_model,
)
```

The direct `Simulator(resolved_runtime)` constructor accepts only
`ResolvedSimulationConfig`. Passing a YAML path to `from_config`, or passing
raw mappings/backend scalars to the direct constructor, is no longer valid.

## Read-only solver-input inspection

`Simulator.source_arrays` returns a detached read-only mapping of point-source
NumPy arrays. It remains `None` before setup and for HEALPix-only skies.
`Simulator.build_solve_request()` likewise snapshots its frequency axis and
point-source columns. Mapping updates, array writes and re-enabling NumPy
writability are rejected. Shape or dtype metadata edits to an inspection array
cannot affect later runs, because array objects are detached on every access.

Code that changed a simulation by editing either public surface must instead
construct a new `Simulator` from the intended configuration or sky inputs.
For independent analysis, take an explicitly writable copy:

```python
columns = simulator.source_arrays
if columns is not None:
    analysis_flux = columns["flux"].copy()
    analysis_flux *= 2  # Changes only the analysis copy.
```

The `SourceArrays` typing contract marks column keys read-only. Lower-level
`SkyModel.as_point_source_arrays()` extraction still returns a caller-owned
dictionary; the runtime snapshot protection applies at the Simulator and solve
request boundaries.

## Canonical simulation results

`Simulator.run()` now returns an immutable `SimulationResult`, and the singular
`Simulator.result` property exposes the identical last successful result.
There is no plural `Simulator.results` alias or dictionary adapter.

```python
result = simulator.run()
assert result is simulator.result

visibilities = result.visibilities  # (time, baseline, frequency, correlation)
assert result.polarization_basis == "linear_xy"      # data, not a constant
assert result.correlations == ("XX", "XY", "YX", "YY")
stokes_i = result.stokes_i()
```

The correlation labels are no longer fixed. Read `result.correlations` and
`result.polarization_basis` instead of hard-coding `XX, XY, YX, YY`; a circular
result reports `RR, RL, LR, LL`. See the receptor section below.

### Linear output now means X=east, Y=north

The east-X correction changes polarized linear-output numbers. The
canonical sky brightness matrix is still ordered `(North, East)`, but the
unrotated linear receptor now applies

```text
P = [[0, 1], [1, 0]]
```

before reporting `(X=east, Y=north)`. The corrected zero-rotation products are

```text
XX=(I-Q)/2  XY=(U-iV)/2  YX=(U+iV)/2  YY=(I+Q)/2
XX-YY=-Q
```

Pure-I output and ideal circular output do not change. For ideal or scalar
linear chains, polarized output is related to the earlier value by

```text
V_new = P V_old P^H
[XX, XY, YX, YY]_new = [YY, YX, XY, XX]_old
```

The matrix permutation swaps the cross-hand values; it does not itself take
their complex conjugates. Consumers that applied a manual Q-sign or X/Y
compensation must remove it.

Feed-asymmetric Jones configuration remains keyed to the physical native feed:
for linear antennas, feed `0` is X/east and feed `1` is Y/north; for circular
antennas they are R and L. Do not swap `G`, `B`, `Rc`, `Kd`, `X`, or `D`
parameters. Re-run any persisted polarized-linear reference products and compare
them against the corrected runtime; do not silently retain old fingerprints.
The `P V P^H` shortcut above is not generally valid when feed-dependent Jones
terms do not commute with the basis change, because those terms act in physical
feed coordinates and require a full re-simulation.

Coordinates, masks, provenance, and fingerprints are available through
`result.time_grid`, `result.frequencies_hz`, `result.channel_widths_hz`,
`result.flags`, `result.weights`, `result.scientific_sha256`, and
`result.provenance_sha256`. Stored Stokes I and per-baseline correlation
dictionaries have no replacement; derive Stokes I from the canonical array.

`Simulator.save()` now takes an exact final artifact path:

```python
from radiosim import ResultFormat

simulator.save("output/result", format=ResultFormat.HDF5)
simulator.save("output/result", format=ResultFormat.SUMMARY_JSON)
```

The old `output_dir`, `filename`, and string-format arguments have no
compatibility overload. `json` was removed because it did not contain
visibilities: use `summary_json` for metadata or `hdf5` for a lossless RadioSim
result. Workflow `overwrite`, `skip_overwrite_confirmation`, and
`prompt_for_output_suffix` were replaced directly:

- `workflow.overwrite: removed before v1.0; use workflow.collision_policy`
- `workflow.skip_overwrite_confirmation: removed before v1.0; use collision_policy=replace`
- `workflow.prompt_for_output_suffix: removed before v1.0; use collision_policy=suffix`
- `workflow.result_format=json: removed before v1.0; use summary_json or hdf5`

Use `collision_policy: error|replace|suffix|prompt`. Prompting is CLI-only,
TTY-only, and limited to valid owned manifested runs.

The two ambiguous visualization inputs were removed with the same exact text:

- `workflow.angle_unit: removed before v1.0; use workflow.visibility_phase_unit`
- `workflow.sky_model_frequency_hz: removed before v1.0; no sky renderer consumes it`

`visibility_phase_unit` is exactly `radians` (default) or `degrees` and controls
only the displayed visibility phase axis. There is no workflow sky-image
renderer, so no workflow field selects a sky-model frequency; a future sky
renderer requires its own typed request.

`Simulator.plot` is keyword-only and takes `plot_type`, `output_dir`, `backend`,
`show`, `overwrite`, and `visibility_phase_unit`. The visibility renderers
`plot_visibility`, `plot_heatmaps`, and `plot_modulus_vs_frequency` now accept a
single `SimulationResult` positional argument; the old `moduli_over_time`,
`phases_over_time`, `mjd_time_points`, `total_seconds`, `freqs`, `baselines`,
and `angle_unit` parameters are removed. Rebuild plots from
`simulator.run()` output instead of assembling per-baseline dictionaries.

## Instrument input

Before migration, telescope identity, layout, location, and diameter could be
split across top-level sections. Replace them with one source:

```yaml
instrument:
  source:
    kind: layout_file
    path: antennas.txt
    format: radiosim
    telescope_name: Example Array
  location:
    longitude_deg: 21.4283
    latitude_deg: -30.7215
    height_m: 1050.0
  default_diameter_m: 14.0
  diameter_overrides:
    - antenna:
        kind: name
        name: HH140
      diameter_m: 12.0
```

The retained file-format names are `radiosim`, `casa_loc`,
`measurement_set`, `uvfits`, and `mwa_metafits`; an `mwa_metafits` source also
needs `antenna_numbering` (see "MWA metafits antenna numbering" below). A
registry request is instead:

```yaml
instrument:
  source:
    kind: known_telescope
    name: HERA
    registry_policy: offline
```

Removed instrument fields map as follows:

| Removed key | Replacement |
| --- | --- |
| `telescope` / top-level `telescope_name` | `instrument.source.telescope_name` for local layouts, or `instrument.source.name` for a known telescope |
| `antenna_layout` | `instrument.source` with `kind: layout_file` |
| `antenna_positions_file` | `instrument.source.path` |
| `antenna_file_format` | `instrument.source.format` |
| top-level `location` (`lon`, `lat`, `height`) | `instrument.location` (`longitude_deg`, `latitude_deg`, `height_m`) |
| `all_antenna_diameter` | `instrument.default_diameter_m` |
| `use_different_diameters` and `diameters` | typed `instrument.diameter_overrides` entries |
| `use_pyuvdata_telescope`, `use_pyuvdata_location`, `use_pyuvdata_antennas`, `use_pyuvdata_diameters` | choose exactly one discriminated source |
| `antenna_layout.fixed_HPBW` | analytic configuration under `beams` |
| `instrument.location.ra` / `.dec` | no replacement; explicit phase-centre input is not implemented |
| top-level `feeds` | the `receptors` section with `default.basis`, `default.feed_rotation_deg`, and `output_basis` |

Unknown or removed keys fail validation with a focused replacement message.

### Site heights: zero and negative accepted, a physical range enforced

`instrument.location.height_m` (and the CLI's `--height`) is a WGS84
ellipsoidal height. Zero and negative heights now set up; previously
`Simulator.setup()` rejected any negative height, and rejected `0.0` at about
half of all sites because the geodetic round trip returned about `-3e-10 m`.
Heights must now lie in `[-12000, 100000]` m (below the deepest point of the
solid Earth's surface up to the Karman line), on every path: configuration
validation raises a schema error, a dataset or known-telescope source whose
embedded height lies outside the range raises `CoordinateFrameError`, and
`get_location_and_time` raises `radiosim.utils.geodesy.SiteHeightError` (a
`ValueError`). A configuration that used a height above 100 km, which used to
set up, must be changed; RadioSim does not model a receiver in space.

### Site latitude and longitude: ranges enforced, sexagesimal YAML rejected

`instrument.location.latitude_deg` must be a finite number in `[-90, 90]` and
`instrument.location.longitude_deg` a finite east-positive longitude in
`[-180, 360)`; both are decimal degrees. A longitude in `[180, 360)` is the
same meridian as the value 360 lower and resolves to it, as before. A value
outside the interval, which used to be wrapped silently (for example `540`
became `-180`), is now rejected on every path: configuration validation
raises a schema error, the CLI's `--latitude` / `--longitude` exit with that
error, a dataset or known-telescope source whose embedded site lies outside
the range raises `CoordinateFrameError`, `get_location_and_time` raises
`radiosim.utils.geodesy.SiteCoordinateError` (a `ValueError`), and
`ResolvedEarthLocation` raises `ValueError`.

RadioSim YAML no longer reads YAML 1.1 sexagesimal numbers or leading-zero
octal integers. An unquoted `longitude_deg: 21:25` used to be the integer
`1285`; it is now the text `"21:25"`, which the numeric field rejects with a
message asking for decimal degrees (`21:25` is `21.416667`). Convert such
values to decimal degrees. A leading-zero integer such as `num_sources: 010`
used to mean octal `8`; it is now read as decimal `10` by integer fields that
accept text, and rejected by strict ones. Write integers without leading
zeros. Booleans (`yes`/`no`/`on`/`off`/`true`/`false`), `1_000`, hexadecimal,
binary, `1.0e+8`, `.inf`/`.nan`, `null` and timestamps are read exactly as
before. A float written without a decimal point, such as `1e8`, remains a
string under YAML 1.1 as it always was: fields that accept numeric text read
it, strict float fields reject it; write `1.0e+8` or `100000000.0`.

## MWA metafits antenna numbering

An `mwa_metafits` source now requires `antenna_numbering`, with no default, and
a document without it is rejected. Before, the antennas were numbered by the
TILEDATA `Antenna` column with no way to choose; that numbering is now
`correlator_input`:

```yaml
instrument:
  source:
    kind: layout_file
    path: 1088285600.metafits
    format: mwa_metafits
    telescope_name: MWA
    antenna_numbering: correlator_input   # the numbers you had before
    tile_height: local_up                 # the positions you had before
```

`tile` numbers by the `Tile` column (as pyuvdata does) and `tile_rank` numbers
the tiles 1 to N in increasing `Tile` order (as WODEN does). The name is
`TileName` in every case, and antenna order, baseline order and number-based
`diameter_overrides` follow the chosen numbering. A non-MWA source that sets
`antenna_numbering` is rejected. The chosen value appears as
`antenna_numbering` in the instrument snapshot's `source` block, which only an
`mwa_metafits` instrument has.

UVFITS export now accepts antenna numbers up to 16777216 (it refused numbers
above 254). It warns, with `UvfitsAntennaNumberWarning`, as a caution when a
number is above 254. Antenna number 0 needs the stated `uvfits_antenna_numbers`
choice (see "UVFITS export choices" below); `correlator_input` numbers from 0,
`tile_rank` from 1.

An `mwa_metafits` file without a `TILEDATA` extension, such as WODEN's copies
of metafits 1088285600, was refused ("missing TILEDATA"). It is now read from
HDU 1 when HDU 1 is a binary table without an `EXTNAME`, the extension
pyuvdata, WODEN and PyFHD read by position, and each antenna's source record
says `HDU 1 (no EXTNAME)`. Any other file without `TILEDATA` is still refused.

UVFITS export also accepts more than 255 antennas; it refused such a run before
it started ("UVFITS requires 1 through 255 antennas"). Nothing needs to change
in a document: such a run is written where it was refused. The choices below
apply as for any array. CASA 6.7.6 `importuvfits` imported 256- and 300-antenna
files written with `add_one` (or numbered from 1) at `float32`, and failed on
the same arrays kept numbered from 0.

## Measurement Set and UVFITS export convention

Every Measurement Set and UVFITS export now states `export_pol_convention`:
`sum` or `avg`. It has no default. Without it, the export is refused before the
run, by name, from `radiosim simulate`, `radiosim --config`, `radiosim
validate`, `Simulator.check_result_format`, `Simulator.save`,
`write_measurement_set` and `write_uvfits`. It is refused for HDF5 and summary
JSON, which hold the result as computed.

- `sum` writes the values every file held before: the visibilities as computed,
  with `XX + YY = I`.
- `avg` writes every correlation multiplied by exactly 2, with
  `I = (XX + YY) / 2`. This is the convention CASA forms Stokes I with. CASA
  6.7.6 read half the source's Stokes I from a `sum` file and all of it from an
  `avg` file.

```yaml
workflow:
  save_results: true
  result_format: ms
  export_pol_convention: sum      # the values written before; avg for CASA
  export_feed_label_order: x_east # linear feeds; see the label-order section
```

```bash
radiosim simulate ... --format ms --export-pol-convention sum --export-feed-label-order x_east
```

```python
simulator.save(path, format=ResultFormat.MS, export_pol_convention="sum",
               export_feed_label_order="x_east")
write_measurement_set(result, path, export_pol_convention="sum",
                      export_feed_label_order="x_east")
```

The file declares the choice:
- through pyuvdata's `pol_convention`, which UVFITS stores as the `POLCONV`
  header keyword and a Measurement Set as the main-table keyword
  `pyuvdata_polconv`;
- in a HISTORY line;
- in the projection record.

`read_measurement_set` and `read_uvfits` divide an `avg` file by 2 again. Both
also refuse a file that declares no convention, including every MS and UVFITS
file written before this change. To replace such a file, run the simulation
again and export it with the choice stated. A result loaded from HDF5 cannot be
exported: the writers accept only a live `SimulationResult`.
`StandardVisibilityData` gains the field `export_pol_convention`, which names
what the file declared, and `build_standard_visibility_data` requires it.
`project_simulation_result` takes `export_pol_convention` as well. Its `UVData`
object stays unscaled and declares `pol_convention="sum"`; the writers apply
the file's convention only when they write.

## Feed angles, mounts and the linear label order in exports

A Measurement Set or UVFITS export of linear feeds now states
`export_feed_label_order`: `x_east` or `x_north`. It has no default; it is
refused by name before the run when missing, from the same places as
`export_pol_convention`, and refused for circular feeds, HDF5 and summary JSON.

- `x_east` writes the order every file held before: RadioSim's X feed (east at
  zero feed rotation) is the file's `x`.
- `x_north` writes RadioSim's Y feed as the file's `x`: `XX` and `YY`, and `XY`
  and `YX`, swap, and so do the two feed angles. This is the IAU order CASA
  uses.

```yaml
workflow:
  save_results: true
  result_format: ms
  export_pol_convention: sum
  export_feed_label_order: x_east    # the order written before; x_north for CASA
```

```bash
radiosim simulate ... --format ms --export-pol-convention sum --export-feed-label-order x_east
```

```python
simulator.save(path, format=ResultFormat.MS, export_pol_convention="sum",
               export_feed_label_order="x_east")
```

`read_measurement_set` and `read_uvfits` undo `x_north` and refuse a linear
file whose record names no order, which includes every linear MS and UVFITS
file written before this change: run the simulation again and export it.
`StandardVisibilityData` gains `export_feed_label_order` (`None` for circular
feeds), which `build_standard_visibility_data` requires for linear
correlations; `project_simulation_result` takes the argument too, and its
`UVData` keeps the `x_east` order.

The feed angles and mount type of every antenna change:

- The feed angles are each antenna's own, with its `feed_rotation_deg`; before,
  every antenna was written `(pi/2, 0)` (linear) or `(0, 0)` (circular)
  whatever its rotation.
- The mount type is the pyuvdata convention of the receptor frame that was
  simulated, not always `fixed`: `celestial` writes `equatorial`, `az_za`
  writes `alt-az` (or the Nasmyth mount), `ludwig3` writes `fixed`, and an
  equatorial mount stays `equatorial`. An unspecified mount, which every layout
  file gives, is written `other` (pyuvdata's value for unknown optics; MS
  `MOUNT` `other`, UVFITS `MNTSTA` 8, which CASA 6.7.6 reads as `BIZARRE`).
  See the table in the configuration guide.
- A UVFITS export of an antenna written `fixed` (`ludwig3`, a full-efield beam,
  or a fixed mount with no frame) is written with one
  `UvfitsFixedMountWarning`: pyuvdata reads its own `MNTSTA` 7 back as `fixed`,
  but CASA 6.7.6 `importuvfits` reads it as `ALT-AZ+BWG-L`. For CASA, write a
  Measurement Set instead. (An earlier change refused this export; queue row
  143 allows it.) Code that called
  `radiosim.io.standard_visibility.export_feed_failures` drops its first
  argument, the format name.
- `ludwig3` with a pointing offset that tilts or turns the boresight cannot be
  exported to MS or UVFITS.
- An instrument loaded from a pyuvdata file reads mount `other` as an
  unspecified mount (it was refused by the receptor frame before).

## UVFITS export choices

A UVFITS export states `uvfits_antenna_numbers` (`keep` or `add_one`) when the
antenna numbers include 0, and `uvfits_precision` (`float32` or `float64`) when
the result is `complex128`. Without them such an export is refused before the
run. To write the file the export wrote before, state `keep` and `float64`,
with `export_pol_convention: sum` (see above):

```yaml
workflow:
  save_results: true
  result_format: uvfits
  export_pol_convention: sum
  export_feed_label_order: x_east # linear feeds
  uvfits_antenna_numbers: keep    # only needed when a number is 0
  uvfits_precision: float64       # only needed for a complex128 result
```

```bash
radiosim simulate ... --format uvfits --export-pol-convention sum --export-feed-label-order x_east --uvfits-antenna-numbers keep --uvfits-precision float64
```

```python
simulator.save(path, format=ResultFormat.UVFITS, export_pol_convention="sum",
               export_feed_label_order="x_east",
               uvfits_antenna_numbers="keep", uvfits_precision="float64")
```

For a file CASA 6.7.6 `importuvfits` reads, state `add_one` (or number the
antennas from 1) and `float32`. `add_one` writes every number plus 1 and records
the offset; RadioSim's reader subtracts it. Both fields are refused for any
other result format. The `UvfitsAntennaNumberWarning` for antenna number 0 is
gone; the one for numbers above 254 stays.

A file that states a precision now also records it: its HISTORY gains the line
`uvfits_precision=float32` or `uvfits_precision=float64`, and its projection
record the field `uvfits_precision`, so such a file's bytes differ from one
written before. Nothing needs to change in a document or a call. RadioSim's
reader still reads files written before, which have no such line.

CASA names an imported UVFITS antenna by its number (`NAME` `1`, `2`, ... or,
for VLA, EVLA and CARMA under `antnamescheme='new'`, `VA01`, `EA01`, `CA1`)
and keeps the file's antenna name in `STATION`; the file cannot change that.
Read the names from `STATION`, or export a Measurement Set, which CASA reads
with the names in `NAME`.

A UVFITS primary header is now budgeted against the reader's 262,144-byte scan
before the file is written. A result with thousands of short history lines,
which was refused after the file was written, now exports with its history
record stubbed or collapsed, as for a HISTORY too long in bytes. A telescope
name too long for any UVFITS header (106,531 characters or more in a
3-antenna `float32` export measured) is refused before the run instead of
after it.

## Baseline selection

The boolean/parallel-list shape is replaced by typed criteria:

```yaml
baseline_selection:
  correlations: cross
  length_filter:
    mode: ranges
    ranges_m:
      - min_m: 10.0
        max_m: 100.0
  azimuth_ranges_deg:
    - start_deg: 170.0
      end_deg: 10.0
```

`use_autocorrelations` and `use_crosscorrelations` become `correlations`.
`only_selective_baseline_length`, `selective_baseline_lengths`, and
`selective_baseline_tolerance_meters` become a typed `length_filter` using
`targets` or `ranges`. `trim_by_angle_ranges` and
`selective_angle_ranges_deg` become typed `azimuth_ranges_deg`.

## Execution and workflow

The removed top-level sections map to:

- `compute` -> backend/offline values under `execution`;
- top-level `precision` -> `execution.precision`;
- `simulators` -> `execution.simulator: rime`;
- `output` -> CLI-only `workflow`.

`workflow` never enters `ResolvedSimulationConfig`, and Python construction
does not execute post-run actions.

### Worker policy: `run(n_workers=...)` removed

`Simulator.run()` no longer accepts `n_workers`, and `progress` is now
keyword-only. The new signature is:

```python
def run(self, *, progress: bool = True) -> SimulationResult: ...
```

Passing the removed keyword raises Python's own `TypeError`:

```text
run() got an unexpected keyword argument 'n_workers'
```

Solver concurrency is declared in the configuration instead, so it is resolved
once, recorded in `result.resolved_config`, and hashed into
`provenance_sha256` like every other execution policy:

```yaml
execution:
  solver:
    workers: 4        # default 1; clamped to the number of time samples
    executor: thread  # the only supported value
  sky_loading:
    max_workers: 4    # loader-side policy, independent of the solver
    executor: auto
```

`execution.n_workers` — the removed configuration field that never reached the
solver — is likewise rejected, with a message naming both replacements.

Solver workers parallelize the time axis only: each worker computes a
contiguous block of time samples and the blocks are reassembled in time order,
so any `workers` value produces a bit-identical result to `workers: 1`. Choose
it for wall-clock time, never for numerical reasons.

### Sky-loader concurrency and offline policy

`load_models_parallel()` no longer defaults `max_workers` to a hard-coded `8`;
the argument is required, and the value comes from
`execution.sky_loading.max_workers` (`null` means
`min(requests, cpu_count, 8)`). The resolved value and the executor that
actually ran are recorded in the summary JSON, so the knob is observable rather
than assumed.

`execution.offline: true` is now authoritative for loaders under both
executors. A configuration that previously reached the network from inside a
worker despite being offline now fails fast with `ConnectionError` instead,
except for pygdsm and PySM3 data already in the local cache, which are read from
there. This is a behavior change for any offline run that was quietly online.

### Solver accumulation restructure

Both solvers assemble one `(B, F, 2, 2)` block per time step and one whole cube
per call, instead of writing each `(time, baseline, frequency)` cell with
`set_at`. Nothing about the result changes — the restructure is asserted
bit-identical against pre-restructure fingerprints for every shipped
configuration — but a functional-array backend no longer pays a whole-cube copy
per cell.

## Backend registry

### `numba` removed; `NumbaBackend` is now `DaskBackend`

The backend named `numba` never compiled a kernel: it called the same NumPy
operations the NumPy backend calls. The name is removed rather than kept as an
alias, because an alias would preserve the false claim.

```yaml
execution:
  backend: dask   # was: numba
  dask:
    chunks: whole_array   # required since queue row 12; see below
```

Since 2026-12-11 `backend: dask` computes on Dask arrays (before, it ran plain
NumPy) and requires `execution.dask.chunks`: `whole_array` or the largest chunk
in bytes, with no default, because the choice can change the last bits of a
result. `execution.dask` is refused with any other backend.
`get_backend("dask")` requires `chunks=`, and `DaskBackend(use_dask_arrays=...)`
is removed. See `docs/user_guide/backends.rst`.

`execution.backend: numba` is rejected by the schema:

```text
execution.backend=numba: removed before v1.0; the backend never compiled any
kernel. Use execution.backend=dask for the NumPy/Dask backend or
execution.backend=numpy.
```

`get_backend("numba")` raises with the same guidance, and the CLI's
`--backend` choice list is `auto|numpy|jax|dask`. The class is now
`DaskBackend`, reporting `dask-cpu` or `dask-distributed`; `mode="gpu"` and the
CUDA validation path are gone (they validated a device and then ran NumPy), and
`jit_compile()` is gone (it had no caller). The rename adds no compilation and
no acceleration. The `numba` install extra is now `dask` (an extra of this
repository's package; RadioSim is not on PyPI, and `pip install radiosim`
installs a different project of the same name).

### `backend: jax` names its device

Since queue row 17 (2026-12-16) a document with `execution.backend: jax` is
refused (`jax_block_required`) until it names the device:

```yaml
execution:
  backend: jax
  jax:
    device: runtime_default   # what backend: jax computed on before
```

`runtime_default` keeps the earlier behaviour: whatever device the JAX runtime
defaults to, the GPU in a CUDA build and the CPU otherwise. `cpu`, `gpu` and
`tpu` are strict: setup refuses the run with `BackendNotAvailableError` when the
process has no such device. `execution.jax` is refused with any other backend
(`jax_block_forbidden`), and under `simulator: mmode` only `cpu` is accepted
(`mmode_jax_device`), since m-mode computes on NumPy on the host. In code:
`SimulationOverrides(backend="jax", jax_device="cpu")`; on the command line:
`--backend jax --jax-device cpu`. `get_backend("jax")` is unchanged.

`JAXBackend.name`, recorded as `actual_backend`, now names the device instead
of the process default backend: `jax-cpu-cpu:0` (was `jax-cpu-cpu`),
`jax-gpu-cuda:0[NVIDIA GeForce RTX 3090]` (was `jax-gpu-gpu`). A JAX run's
`provenance_sha256` moves with it; `scientific_sha256` does not include the
backend, and a document without `backend: jax` keeps both digests.

### `auto` precedence and `supports_gpu`

`get_backend("auto")` no longer returns the NumPy-delegating backend. It
returns the JAX backend only when JAX reports a **non-CPU** device, and the
NumPy backend otherwise; it never selects Dask, because reporting `dask` for a
run that executes plain NumPy is the misreporting this change exists to remove.
Recorded `actual_backend` provenance values change accordingly, and
`provenance_sha256` changes with them.

`RIMESimulator.supports_gpu` is now `False`. It reported `True` while executing
host-side NumPy.

### Deterministic backend selection

The earlier 0.3.0 correction above still allowed `get_backend("auto")` to
probe JAX and select it when the runtime exposed a non-CPU device. `auto` now
checks only whether NumPy can honor the requested precision. It never imports
or probes JAX, never selects Dask, and raises `BackendNotAvailableError` when
NumPy cannot honor the request.

An unqualified `get_backend("jax")` now uses JAX's runtime-default device; it
no longer means “request GPU, then fall back to CPU.” Explicit
`device="cpu"`, `"gpu"`, and `"tpu"` requests and the direct `gpu` / `tpu`
aliases are strict. An unavailable device raises `BackendNotAvailableError`
without a CPU fallback and retains the runtime failure as its cause. Generic
device-resource reporting likewise no longer uses JAX as a fallback; use
`list_backends()` or `get_backend_info()` when explicit JAX discovery is
intended.

Third-party `VisibilitySimulator` subclasses now inherit
`supports_gpu = False` rather than `True`. Returning `True` requires an
an end-to-end measured accelerator run of that exact
implementation. The shipped `RIMESimulator` was explicitly false at that point;
it is `True` since one NVIDIA GPU was measured.

### `ArrayBackend` additions

Third-party backend implementations (there are none in tree) gain four members
and one widened signature:

```python
def stack(self, arrays, axis=0): ...          # the solvers' accumulation primitive
def add(self, a, b): ...                      # hybrid component summation
@property
def supports_compilation(self) -> bool: ...   # base default False
def compile(self, func): ...                  # base default: identity
def synchronize(self, arr=None): ...          # now takes the array to block on
```

`synchronize()` without an argument keeps its previous best-effort behavior,
which orders none of the caller's work; pass the array, or a JAX timing
measures dispatch rather than computation.

### Initial 0.3.0 CPU-only JAX dependency

At the 0.3.0 migration point, every declared Pixi environment carried a
CPU-only `jax`/`jaxlib`, so the NumPy/JAX parity tests ran in the
standard gate rather than skipped. A missing JAX remains a broken standard
environment and fails loudly.

Later readiness work leaves the `default`, `py312`, and `crossval`
environments CPU-only and adds a separate Linux `gpu` environment with a strict
CUDA preflight. That isolated environment is readiness infrastructure, not an
accelerator measurement or capability claim. The first accelerator measurement
came later; see [the backend guide](user_guide/backends.rst).

## Hybrid results and serialization

`visibility.sky_representation` accepts a third value, `hybrid`, which solves a
point component and a HEALPix component on one shared instrument, beam system,
receptor set, time grid, and backend, and sums them into one canonical
`SimulationResult`. Every result — hybrid or not — now records which components
it solved:

```python
result.solver.sky_representation      # "point_sources" | "healpix_map" | "hybrid"
result.solver.components              # ("point",) | ("healpix",) | ("point", "healpix")
result.solver.component_element_counts
result.performance.solver_point_seconds
result.performance.solver_healpix_seconds
```

Component names and counts are deterministic and are part of the scientific
identity, so `scientific_sha256` changes for every result, including
single-component ones, and a hybrid result can never collide with a
single-component one over the same instrument and sky numbers. The two timings
are nondeterministic and stay out of both fingerprints. Do not compare
fingerprints across this boundary.

### Two silent conversions became explicit

Before this change, a sky model carrying both kinds of payload was quietly
reduced to whichever one the requested representation named. Both reductions are
now rejected, because both silently changed the science.

`sky_representation: point_sources` against a model that still carries a HEALPix
payload:

```text
visibility.sky_representation=point_sources would discard the HEALPix payload
carried by the resolved sky model. Request hybrid to sum both components, or set
visibility.allow_lossy_point_materialization=true to convert the HEALPix payload
to point sources.
```

`sky_representation: healpix_map` against a model that contributes point
sources:

```text
visibility.sky_representation=healpix_map would rasterize {n} point source(s)
into the HEALPix grid, which quantizes positions to pixel centers. Request
hybrid to sum both components, or set
visibility.allow_lossy_point_rasterization=true to opt in.
```

`visibility.allow_lossy_point_rasterization` is a new boolean, defaulting to
`false`. A configuration that relied on the old silent rasterization must either
move to `hybrid` (which sums both components with no loss) or set the flag and
accept the quantization. None of the shipped configurations relied on it.

### HDF5 schema `6.0.0` and `extended` output precision

HDF5 results moved to schema `6.0.0`. The per-sample time arrays `utc_jd1`,
`utc_jd2` and `integration_time_seconds` are stored once, as the
`coordinates/time` datasets; `provenance/resolved_config_json` no longer
repeats them inside `observation.time_grid`, which keeps only its scalar
fields. `load_result_hdf5` puts the arrays back, so
`LoadedSimulationResult.resolved_config_snapshot` is unchanged. Code that read
the arrays from the stored JSON with `h5py` must read the datasets instead.
`scientific_sha256` and `provenance_sha256` do not change. Schema `5.0.0` files
are rejected with `UnsupportedSchemaVersionError` and are not upgraded in
place; re-run the simulation to write a `6.0.0` file.

A run with `execution.precision.output: float128` (the `extended` preset)
produces `complex256` visibilities, which HDF5, Measurement Set and UVFITS
cannot store. That combination is now refused before the run by
`Simulator.check_result_format`, `radiosim validate` and config mode, with
`UnrepresentableResultDtypeError` (a subclass of `FormatRepresentationError`).
Save such a run as `summary_json` (metadata only), or set `output` to `float64`
or `float32` to keep the visibilities. The CLI message `<format> cannot
represent the configured output precision` is gone; match on the new error
class instead. `planned_result_dtype` returns `"complex256"` for `float128`
where it returned `None`.

### HDF5 schema `5.0.0`

HDF5 results moved to schema `5.0.0`. It adds one required root attribute,
`pol_convention`, which is always `"sum"`: the stored visibilities satisfy
`XX + YY = I`. The scientific and provenance fingerprints are unchanged: the
same run gave the same `scientific_sha256` and `provenance_sha256` as before
the change. The reader refuses a `5.0.0` file without the attribute, or with
any other value, by name. Schema `4.0.0` files are rejected with
`UnsupportedSchemaVersionError` and are not upgraded in place; re-run the
simulation to write a `5.0.0` file. A result loaded from HDF5 is not
re-exported, so a stored `4.0.0` result has no conversion path. The in-memory
`SimulationResult` (and a loaded one) declares it as `result.pol_convention`.

### HDF5 schema `4.0.0`

HDF5 results moved to schema `4.0.0`, which adds the optional `jones/` group:
`enabled_terms`, `chain_order`, `term_snapshots_json`, `mount_types_json`, and
`jones_sha256`. The group is written only when a run enables a Jones term, and
a file without it reads as "no optional terms enabled". This preserves the
optional group's structural absence for the current empty optional-term
inventory; it does not preserve visibility values from earlier releases or scientific
fingerprints.

Schema `3.0.0` files are rejected with `UnsupportedSchemaVersionError` and are
not upgraded in place. Re-run the simulation to write a `4.0.0` file.

### HDF5 schema `3.0.0`

HDF5 results moved to schema `3.0.0`. `provenance/solver_json` gains
`components` and `component_element_counts`; `provenance/performance_json`
gains `solver_point_seconds` and `solver_healpix_seconds`. No visibility array
shape, dtype, correlation order, weight, or flag semantics changed.

Schema `1.0.0` and `2.0.0` files are both rejected with
`UnsupportedSchemaVersionError`, and neither is upgraded in place — there is no
upgrade path by design. Re-run the simulation to write a `3.0.0` file.

The reader validates the two new records against the canonical dataclass field
sets, bounds the component list, and cross-checks the declared
`sky_representation` against the embedded resolved configuration, all before
any science payload is allocated. A file whose solver record was edited to
relabel a point-only result as hybrid is rejected as an unsafe input.

### Summary JSON `1.1.0` and standard formats

The summary JSON reports the components and both timings in its existing
`solver` and `performance` blocks, and its `schema.version` moves `1.0.0` →
`1.1.0`. The bump is deliberately minor where the HDF5 schema takes a major
one: nothing was removed or retyped, every `1.0.0` key survives at the same
path with the same meaning, and the document has no reader to break.

Measurement Set and UVFITS have no schema change. Their `HISTORY` gains three
lines, because a summed hybrid visibility is not reconstructible from either
file otherwise:

```text
sky_representation=hybrid
solver_components=point,healpix
solver_component_element_counts=20,3072
```

The same facts also travel inside the `RADIOSIM_PROJECTION_JSON=` record's
`solver` object.

## Beam input

The flat beam object and BeamManager compatibility keys are rejected rather
than translated. Choose one complete tagged mode. The runnable replacement for
the former shared analytic default is:

```yaml
beams:
  mode: analytic
  model:
    kind: circular_aperture
    taper:
      kind: gaussian
      edge_taper_db: 10.0
```

For FITS declarations, use `mode: shared_fits` with `beam.path`,
`mode: per_antenna_fits` with ordered `assignments`, or `mode: mixed` with an
`analytic_model` and ordered analytic/FITS choices. All four modes now resolve,
load, and run through the canonical `BeamSystem`; FITS declarations are limited
to the documented scalar subset and never fall back to analytic evaluation.

| Rejected key | Replacement or reason |
| --- | --- |
| `beam_mode` | `beams.mode` with a complete `analytic`, `shared_fits`, `per_antenna_fits`, or `mixed` shape |
| `per_antenna` | `beams.mode: per_antenna_fits` and `beams.assignments[]` |
| `beam_file` / `beam_file_path` | a tagged FITS source at `beams.beam` or `beams.assignments[].beam` |
| `antenna_beam_map` / `beam_assignment` | ordered tagged `beams.assignments[]` entries |
| `beam_files` / `beams_per_antenna` | ordered FITS assignment entries |
| `beam_peak_normalize` | `normalization: peak` on each FITS source |
| `beam_interp_function` / `beam_freq_interp` | `angular_interpolation: bilinear` or `bicubic` and `frequency_interpolation: cubic` or `linear` |
| `beam_za_max_deg` / `beam_za_buffer_deg` | no replacement; the full visible hemisphere |
| `beam_freq_buffer_hz` / `beam_freq_buffer_mhz` | no replacement; the full declared frequency axis |
| `aperture_shape` | tagged `beams.model.kind` |
| `taper` | `beams.model.taper.kind`, or `taper_profile.kind` for analytical illumination |
| `edge_taper_dB` | `edge_taper_db` on a Gaussian, parabolic, or parabolic-squared direct taper |
| `feed_model` / `feed_computation` | an `analytical_illumination` or `numerical_illumination` model with typed `illumination` |
| `feed_params` | typed `focal_ratio` plus `q`, `b_over_lambda`, or `height_wavelengths`, and the required `pattern` |
| `reflector_type` / `magnification` | a tagged `reflector`; Cassegrain alone accepts `magnification` greater than one and requires `secondary_diameter_m` |
| `aperture_params` | explicit rectangular lengths or elliptical diameters on the selected model |
| `use_beam_file` / `use_different_beams` | select the corresponding tagged mode directly |
| `default_beam_id` | no replacement; author a complete assignment list |
| `all_beam_response` | no replacement; select a complete tagged model or source |

Unknown fields remain errors. Configuration resolution never reads BeamFITS
content; canonical loading occurs during setup.

### Illumination `pattern`, dipole normalization and the Cassegrain shadow

`analytical_illumination` and `numerical_illumination` changed in four ways
(owner decision D17). Every illumination beam's fingerprints change, because
the resolved model now carries `pattern`. Its numbers change under
`pattern: feed`, for the analytical dipole at any height other than 0.25
wavelengths, and for every Cassegrain beam (the second mirror's shadow). Under
`pattern: aperture` at prime focus they need not change: in three cases
measured (numerical horn, numerical waveguide, analytical horn with a Gaussian
profile; 200 angles each) the voltages are bit-identical to the previous
code's.

- **`illumination.pattern` is required** on `corrugated_horn`,
  `open_waveguide` and `dipole_ground_plane`, with no default. Say which kind of
  number the formula is: `feed` (the pattern radiated from the focus; the dish
  field adds the paraboloid space attenuation `(1 + cos psi)/2`) or `aperture`
  (the field on the dish itself). `aperture` reproduces the old horn and
  waveguide numbers; the old code used the formula unchanged.
- **The dipole is normalized to its on-axis value**, in both readings:
  `cos(psi) sin(2 pi h cos(psi)) / sin(2 pi h)`. Only `h = 0.25` keeps its old
  numbers. `height_wavelengths` must now be below 0.5.
- **The rim must lie below 90 degrees from the axis**: the effective focal ratio
  (`magnification * focal_ratio` for Cassegrain, `focal_ratio` for prime focus)
  must exceed 0.25. At `f/D = 0.25` the old analytical path returned a
  372.9 dB edge taper without an error.
- **`analytical_illumination` rejects a rim at least as bright as the centre**,
  naming `numerical_illumination`, which accepts it.
- **`cassegrain` requires `secondary_diameter_m`**, the second mirror's diameter,
  and both models now leave its central shadow unlit. It must be smaller than
  every assigned antenna's diameter.

```yaml
# before
illumination: {kind: corrugated_horn, focal_ratio: 0.4, q: 1.15}
reflector: {kind: cassegrain, magnification: 2.0}
# after (feed: q describes the horn's own radiation pattern)
illumination: {kind: corrugated_horn, pattern: feed, focal_ratio: 0.4, q: 1.15}
reflector: {kind: cassegrain, magnification: 2.0, secondary_diameter_m: 1.4}
```

`radiosim.core.jones.beam.analytic.dipole_ground_plane_illumination` is
normalized the same way and raises `ValueError` outside `0 < h < 0.5`; the new
`paraboloid_space_attenuation` returns `(1 + cos psi)/2`. Analytical
illumination handlers carry a new `illumination_gap` record, described in the
beam models guide.

### New: `beams.pointing` and `beams.surface_error`

Two optional per-antenna blocks were added. Both are additive: omit them and
the cube, every beam fingerprint, and `scientific_sha256` are exactly what they
were.

```yaml
beams:
  mode: analytic
  model: {kind: circular_aperture}
  pointing:
    default: {form: azimuth_tilt, azimuth_offset_deg: 0.0, elevation_offset_deg: 0.1}
  surface_error:
    default: {rms_surface_error_m: 0.002}
```

`pointing` is a deterministic mount mispointing, composed as the two encoder
errors of an alt-az mount; `surface_error` is the Ruze (1966) random-surface
RMS in metres, applied to the voltage beam as the square root of the power
efficiency. Both closed forms are public as
`radiosim.core.beam.runtime.ruze_power_efficiency` and `ruze_voltage_factor`.
See the beam guide for the exact geometry and the alt-az keyhole degeneracy.

### New: `beams.squint` and non-scalar `E`

One more optional per-antenna block was added, and it is
additive on the same terms as `pointing` and `surface_error` above: omit it
and the cube, every beam fingerprint, and `scientific_sha256` are exactly what
they were, and the no-squint `BeamSystem.evaluate_jones` call surface,
behaviour, and results are byte-identical to before.

```yaml
beams:
  mode: analytic
  model: {kind: circular_aperture}
  squint:
    default:
      convention: differential_pointing_exact_v1
      reference_frequency_hz: 1.5e8
      per_feed_offset_deg_at_reference: 2.0
      mechanical_feed_position_angle_deg: 35.0
      positive_native_feed: x
```

When a squint block *is* authored, three surfaces widen:

- **`E` is generally full**, not scalar, for a squint-carrying antenna. The
  chain order stays `H G B Rc Kd X D C E P T Z`; only what `E` itself
  contains changes. For any circular receptor the composed `E` still reduces
  to an exact scalar-plus-`sigma_y` form independent of the feed rotation, so
  the non-scalar effect is observable only on a linear receptor. See the beam
  guide's squint section and the Jones-matrix guide's chain-order discussion.
- `BeamSystem.evaluate_jones` keeps its call surface: the boresight keywords
  it briefly took were removed again by the D18 change (see "Body frames,
  pointing forms and squint conventions" below), because the beam system
  resolves each antenna's body frame at load.
- `radiosim.core.beam.load_beam_system` gains one keyword-only parameter,
  `receptors: ResolvedReceptorSet | None = None`. It is required whenever any
  resolved antenna carries `beams.squint`, because the composed `E` is built
  from that antenna's own resolved receptor basis and static feed rotation —
  the same authority the solver's `C` term comes from, so the two can never
  disagree.

`beams.squint` is accepted only on the `analytic` beams mode; a `shared_fits`,
`per_antenna_fits`, or `mixed` document that also authors a squint block is
rejected. No migration is needed for a document that does not author
`beams.squint`.

### New: `beams.beam.normalization: uvbeam_peak_common_v1`

A BeamFITS source's `normalization` field accepted exactly one value, `peak`.
It now accepts a second, `uvbeam_peak_common_v1`, and that
one field is the whole activation surface for the full-efield subset.

```yaml
beams:
  mode: shared_fits
  beam:
    kind: fits
    angular_interpolation: bilinear
    path: beams/shared.beamfits
    normalization: uvbeam_peak_common_v1   # was: peak (still the default)
```

**Nothing changes for a document that keeps `peak`.** The default is unchanged,
and an existing `peak` run has the same resolved configuration, the same beam
fingerprints, the same `scientific_sha256`, the same HDF5 `provenance/beam_json`
bytes, and the same result cube as before.

When the new literal *is* authored, three things widen:

- **`E` is a generally full 2x2 matrix**, not a scalar on the diagonal. The
  file's complete complex `data_array` is converted by the frozen constant
  `M = [[0, 1], [-1, 0]]` into the beam-frame mixed-sign tangent pair
  `(-e_theta, +e_az_uv)` to give `J_native`, and the beam runtime composes
  `E = C^dagger J_native R(psi(s))` from the antenna's own resolved receptor
  matrix and the per-direction rotation from the celestial `(North, East)`
  basis into that pair, so `C E == J_native R(psi(s))` exactly (see
  "Full-efield beams rotate the sky basis into the beam frame" below). The chain order stays
  `H G B Rc Kd X D C E P T Z`; only what `E` contains changes. Both cross-hand
  correlation products become non-zero, in both output bases. See the beam
  guide's full-efield section and the Jones-matrix guide's chain-order
  discussion.
- **The two literals are two accepted subsets of the same file, not a
  widening.** RadioSim renormalizes nothing under either. A file the scalar
  subset accepts is generally rejected by the full-efield subset, and the
  reverse; in particular the full-efield subset requires the stored
  `basis_vector_array` to be exactly the native identity, requires a
  full-stored-grid unit peak at every intrinsic frequency (a visible-row-only
  peak is rejected), requires the zenith row to satisfy the de-spin predicate
  `J(az_uv) = J(az_ref) R(az_uv - az_ref)`, requires the converted azimuth seam
  to satisfy the second-difference continuity predicate, and requires the
  file's feed pair, feed angles and derived x-orientation to agree with *every*
  antenna it is assigned to under the `receptors` section.
- **`BeamFileProvenance` gained seven optional fields**, appended after
  `normalization_absolute_tolerance` in declaration order:
  `accepted_subset_version`, `radiosim_normalization`, `resolved_feed_array`,
  `derived_x_orientation_verdict`, `basis_vector_convention`,
  `factorization_convention`, and `stored_grid_peak_by_frequency`. Each is
  declared `<type> | None = None` and is left `None` on the `peak` path, where
  it is omitted from both the beam snapshot and the canonical fingerprint
  payload — which is what keeps a `peak` document's bytes unmoved. Existing
  keyword construction of `BeamFileProvenance` stays valid. One existing field
  became nullable: `x_orientation` is now `str | None`, because pyuvdata
  legitimately derives no orientation for a rotated linear receptor or for a
  circular receptor whose static rotation is neither 0 nor pi/2. The scalar
  path still records exactly `"east"`. `basis_vector_convention` records the
  literal `uvbeam_theta_phi_chain_tangent_v1`, whose frozen definition is the
  constant `M` and the mixed-sign chain basis above.

`beams.squint` and `beams.aperture_physics` are accepted only on the `analytic`
beams mode, so neither can be combined with either BeamFITS subset. No
migration is needed for a document that does not author
`uvbeam_peak_common_v1`.

### New: `file_normalization` and `zenith_row_tolerance` on a full-efield FITS source

An E-field file exported by an electromagnetic solver (CST and the like) was
refused under `uvbeam_peak_common_v1` until it had been converted with
pyuvdata: its zenith row was not single-valued within the strict bound
`atol + rtol * scale` (`1e-12 + 1e-10 * scale` for `complex128`), and it was labelled
`data_normalization: physical`. Two opt-in fields now do that conversion on
RadioSim's private copy:

```yaml
beams:
  mode: shared_fits
  beam:
    kind: fits
    angular_interpolation: bilinear
    path: HERA_NicCST.beamfits
    normalization: uvbeam_peak_common_v1
    file_normalization: physical   # default: peak
    zenith_row_tolerance: 0.001    # default: unset (strict)
```

- `file_normalization: physical` requires the file to say `physical`,
  divides every channel by its maximum over both vector axes, both feeds and
  the whole stored grid, and resets the bandpass to one. The file's own
  per-channel scale is therefore discarded; a spectral gain belongs in the `B`
  term.
- `zenith_row_tolerance` sets the relative bound on the spread of the de-spun
  `za = 0` row (`0 < t <= 0.1`) and replaces that row by its de-spun azimuth
  mean. It runs before the rescale, so a beam whose maximum is at the zenith
  is rescaled by the averaged value.

Both are rejected with `normalization: peak`. If you converted a file
yourself with that recipe, you can point at the original file instead: the
result is the same to the last bit for the two HERA beams. A document that
authors neither field (or writes the default `file_normalization: peak`)
keeps its beam fingerprints, its configuration echoes, `scientific_sha256`
and `provenance_sha256`. Authoring either field changes all of these.

### Moved: `beam/TODO.md` became a scope document

`src/radiosim/core/jones/beam/TODO.md` no longer exists. It was an in-source
wish list shipped inside the installed package with no dispositions and no
owner; nothing in it was a promise.

## Body frames, pointing forms and squint conventions (D18)

Every `beams.pointing` entry now states its form. Add `form: azimuth_tilt` to
an existing entry; nothing else about its two angles changes.

```yaml
beams:
  pointing:
    default: {form: azimuth_tilt, azimuth_offset_deg: 30.0, elevation_offset_deg: 2.0}
    per_antenna:
      - antenna: {kind: number, number: 3}        # an equatorial antenna
        form: hour_angle_declination
        hour_angle_offset_deg: -15.0
        declination_offset_deg: 4.0
```

`hour_angle_declination` is accepted only on an `equatorial` antenna
(`PointingFormMountError` otherwise).

An equatorial antenna is now turned by its own axes (the polar-axis body frame
of `radiosim.core.beam.body_frame`), not by the alt-az construction. An
equatorial antenna with a pointing offset therefore gives a different beam
orientation and squint direction than before; without an offset nothing
changes. `load_beam_system` needs `site_latitude_rad` for such an antenna.

A squint record on linear feeds changes its convention literal:

```yaml
squint:
  default:
    convention: differential_pointing_exact_v1   # was cotton_uson_exact_v1
    positive_native_feed: x
```

`cotton_uson_exact_v1` stays for `r`/`l`. The physics of a linear record is
unchanged.

The squint feed angle is now a pure body-frame angle,
`beta_feed = mechanical + nu * el` with `nu = +1` (Nasmyth right), `-1`
(Nasmyth left) or `0`. Results change for squinting alt-az and Nasmyth antennas
with a pointing offset (the parallactic term is gone) and for squinting
equatorial antennas with an offset (the frame changed); an unpointed alt-az or
Nasmyth antenna with squint now runs instead of raising
`BeamAngularDomainError`. `BeamSystem.evaluate_jones` no longer takes
`boresight_parallactic_rad` or `boresight_altitude_rad`: drop them from any
direct call.

## Removed low-level beam APIs

The former `BeamManager`, `BeamFITSHandler`, `BeamJones`,
`AnalyticBeamJones`, and `FITSBeamJones` classes were parallel mutable runtime
surfaces and have been deleted. Their imports fail immediately; there is no
compatibility shim. Resolve strict configuration to canonical assignment state
and use `BeamSystem` or `Simulator.beam_system` instead.

The dictionary-taking `compute_aperture_beam` composition function was also
removed. The mutable registries and feed-to-composition bridges were deleted
with it. The plotting helpers were deleted as a second raw-schema surface. Use
the retained independent numeric primitives under
`radiosim.core.jones.beam.analytic` for formula-level work, or configure a
typed analytic model and evaluate it through `BeamSystem`. Application plots
should consume canonical evaluated data rather than reconstructing a second
raw beam schema.

Old raw beam keys and default IDs have no runtime translation. Old solver
signatures that accepted a manager, handler dictionary, or optional beam
mapping must pass the exact canonical `BeamSystem` required by the current
solver boundary. Missing low-level imports and old call signatures fail
directly instead of selecting identity or analytic fallback behavior.

### Illumination primitives renamed

"Feed" now means the receiving receptor only. The beam subsystem's aperture
**illumination** primitives were renamed so the two vocabularies cannot be
confused, and the module that defines them was rehomed. The renames are direct;
there are no aliases.

| Removed name | Replacement |
| --- | --- |
| `radiosim.core.jones.beam.analytic.feed` (module) | `radiosim.core.jones.beam.analytic.illumination` |
| `corrugated_horn_pattern` | `corrugated_horn_illumination` |
| `open_waveguide_pattern` | `open_waveguide_illumination` |
| `dipole_ground_plane_pattern` | `dipole_ground_plane_illumination` |
| the `theta_feed` keyword on those three functions | `theta_illumination` |

`prime_focus_angle`, `cassegrain_angle`, and `compute_edge_angle` keep their
names and move with the module. Importing them from the package root
`radiosim.core.jones.beam.analytic` is unaffected. `feed_array`, `feed_angle`,
`x_orientation`, and `UnsupportedBeamFeedError` are **not** renamed: those
describe the receiving receptor and are correctly named.

## Receptors and polarization basis

Receptor physics is implemented for ideal orthogonal two-feed receptors. The
removed top-level `feeds` object is replaced by a `receptors` section, and the
correlation labels, HDF5 schema, and Stokes `V` sign all changed with it. There
is no compatibility flag for any of it.

The `feeds` key is rejected with an exact pointer:

- `feeds: top-level 'feeds' was replaced by the receptor model`

The runnable replacement, which is also the default when the section is omitted,
is:

```yaml
receptors:
  default:
    basis: linear
    feed_rotation_deg: 0.0
  overrides: []
  output_basis: auto
```

Old receptor-shaped keys map as follows, each with its own exact message:

| Rejected key | Replacement or reason |
| --- | --- |
| top-level `feeds` | the `receptors` section |
| `receptors.default.feed_type` | `receptors.default.basis`, exactly `linear` or `circular` |
| `receptors.default.n_feeds` | no replacement; every antenna has exactly two feeds, and single-feed or multi-feed antennas are rejected |
| `receptors.default.feed_angle_deg` | `receptors.default.feed_rotation_deg`, an offset from the nominal orientation of the selected basis |

A `basis` other than `linear` or `circular`, and an `output_basis` other than
`auto`, `linear`, or `circular`, are rejected at schema validation. Naming
`output_basis: auto` for an array with mixed native bases is rejected at
resolution with `AmbiguousOutputBasisError`, which reports both antenna counts;
name the basis explicitly instead. Receptor resolution no longer looks at
`mount_type` at all, and a non-zero `feed_rotation_deg` combined with an enabled
parallactic-angle term is no longer rejected — see **Parallactic angle and
mount types** under *Jones terms and the visibility strategy selector*.

The stub constructors are removed, not deprecated:
`ReceptorConfigJones(feed_type=...)` and
`BasisTransformJones(from_basis=..., to_basis=...)` no longer accept those
keywords, or positional arguments. Both terms are now constructed from a
resolved receptor set and a solver instrument view, and both are always present
in the Jones chain. The solver entry points and the result factory gained a
required `receptors` parameter with no default; pass the
`ResolvedReceptorSet` that `resolve_receptors()` returns.

Three superseded polarization helpers were removed outright, not deprecated,
because each had no production caller:

| Removed symbol | Replacement |
| --- | --- |
| `radiosim.core.polarization.visibility_to_correlations` | no replacement; it hard-keyed the earlier linear labels, which the basis-aware `CORRELATION_LABELS` table (`radiosim.core.polarization_basis`) supersedes |
| `radiosim.core.polarization.mueller_from_jones` | no replacement; it only ever raised `NotImplementedError` and was never reachable from the `radiosim.core` package surface |
| `radiosim.core.receptor.PolarizationBasisName` | `radiosim.core.polarization_basis.PolarizationBasis` |

Each now fails immediately: `radiosim.core.visibility_to_correlations` raises
`AttributeError`, and `from radiosim.core.polarization import
mueller_from_jones` and `from radiosim.core.receptor import
PolarizationBasisName` both raise `ImportError`. There is no migration text
carried by those errors because none of the three had a replacement to name;
this table is that replacement statement.

Two scientific consequences have no opt-out:

- **Stokes `V` sign.** `stokes_to_coherency` now builds
  `[[I + Q, U + iV], [U - iV, I - Q]] / 2`, and `coherency_to_stokes` derives
  `V` from the `[0, 1]` element to match. The previous matrix was the mirror
  image under `V -> -V`. The blast radius is exactly the cross-hand
  correlations of sources with non-zero Stokes `V`; every `V = 0` result, every
  parallel hand, and every `stokes_i()` value is bit-identical to before.
- **Fingerprints.** `scientific_sha256` changes for every result, because the
  resolved receptor set is part of the canonical scientific identity. Do not
  compare fingerprints across this boundary.

HDF5 results moved to schema `2.0.0`, which adds the `receptors` group and makes
the stored correlation labels basis-driven. Schema `1.0.0` files are rejected
with `UnsupportedSchemaVersionError` and are not upgraded in place; re-run the
simulation. (Schema `2.0.0` has since been superseded by `3.0.0` — see
[Hybrid results and serialization](#hybrid-results-and-serialization) — and is
rejected on the same terms.) Measurement Set, UVFITS, the summary JSON, and
every renderer read
the resolved basis rather than assuming the linear labels. See
[`docs/api/io.rst`](api/io.rst) for the complete polarization mapping and
[`docs/user_guide/jones_matrices.rst`](user_guide/jones_matrices.rst) for the
receptor mathematics, the cross-basis output-native interpretation boundary,
and the parallactic-angle boundary.

## Frequency and configuration I/O

Frequency input requires `mode: grid` or `mode: explicit`; explicit centers in
`channel_frequencies_hz` require matching `channel_widths_hz`. Grid input
requires `channel_width` in `frequency_unit`. `load_config()` returns a resolved bundle,
`resolve_config()` accepts a mapping/model plus source context, and
`dump_config()` accepts only a `RadioSimConfig` input model. Removed custom
model methods should be replaced by those functions or standard `model_dump`.

Paths are source-aware: YAML paths use the document parent, mapping/model
relative paths require `base_dir`, and override paths use the captured call
directory. `~` is expanded; environment-variable syntax is rejected.

## Jones terms and the visibility strategy selector

`visibility.calculation_type` was removed before v1.0. It validated
`direct_sum` and `spherical_harmonic`, and no module in `src/radiosim` ever
read either value: `direct_sum` was a no-op and `spherical_harmonic` was
rejected by a validator that named a tier. A document that still sets it is
rejected with:

```text
visibility.calculation_type was removed before v1.0; the solver strategy is
selected by 'execution.simulator' ('rime' or 'mmode').
```

Delete the key. `execution.simulator` is the one strategy selector, its accepted
values are exactly the keys of the simulator registry (`rime` and `mmode`), and
that equality is asserted by a standing test so a second, unread selector cannot
reappear. The m-mode solver arrived as exactly such a registration
(`execution.simulator: mmode`), not as a value on the removed field.

### Receptor frame: `jones.P` replaced by `receptors.frame`

Owner decisions D01 and D02 (queue row 100). A scalar beam carries no feed
orientation, so which way its receptors point on the sky is now one array-wide
choice, `receptors.frame`, with three values and **no default**:

| Value | Receptors at each direction | Earlier equivalent |
| --- | --- | --- |
| `celestial` | celestial North/East (`X` = celestial East) | a `fixed` or unspecified mount with no `jones.P` |
| `az_za` | the direction's own vertical circle (pyuvsim, matvis, WODEN, OSKAR) | an `alt-az` or Nasmyth mount with `jones.P` |
| `ludwig3` | Ludwig-3 about the antenna's boresight: the ground-fixed frame | none |

What breaks, and the edit for each:

- **`jones.P` is removed.** A document that writes it is rejected at schema
  validation with a hint naming `receptors.frame`. Delete the block and set
  `receptors.frame: az_za` to keep the former per-direction rotation; the
  cubes are bit-identical (one run of the two-antenna test fixture with three
  random polarized sources on an `alt-az` mount, compared element by element).
  Rule R15 (a rotating mount without `jones.P` was rejected) is gone with it.
- **A polarized run must name the frame.** A run whose sky carries Stokes Q or
  U, with a scalar or squinted beam on a `fixed`, unspecified, `alt-az` or
  Nasmyth mount, is rejected with `ReceptorFrameRequiredError` after the sky
  loads. So is an unpolarized run whose antennas would not all be rotated
  alike (mixed mounts, different pointing offsets, or a mix with `equatorial`
  or full-efield antennas). Add `receptors.frame: celestial` to keep a
  fixed-mount run's former values exactly (bit-identical on the same fixture
  with an unspecified mount). A homogeneous array under a Stokes I (and V) sky
  needs nothing.
- **`ludwig3` on a rotating dish parked at the zenith** needs
  `receptors.default.parked_feed_angle_deg` (or a per-antenna override): the
  rotation of the parked dish's feed frame about the zenith, North through
  East. Missing, it is rejected with `ParkedFeedAngleError`; set where it is
  not read (another frame, a non-rotating mount, a boresight tilted off the
  zenith), it is rejected too.
- **`az_za` rejects a source exactly at the zenith** (`ReceptorFrameDomainError`),
  which `jones.P` resolved by the signs of floating-point zeros.
- **`receptor_sha256` and `scientific_sha256`** change for a run that names a
  frame or a parked feed angle, since both enter the receptor fingerprint. A run
  that names neither keeps its fingerprint. A former `jones.P` run's
  `jones_sha256` changes, because the `P` block is no longer in its Jones
  record.
- **`mmode` applies the same rule and the same three frames**; see
  "m-mode: receptor frames, full-efield beams, Gaussians and Q/U transport".
- **`ParallacticAngleJones`** is now built by the solver from the frame, not
  from a `jones:` block: its constructor takes `latitude_rad`, `frame` and one
  `ReceptorFrameAntenna` per antenna row (`radiosim.core.receptor.receptor_frame_plan`).

### Analytic `short_dipole` beam (full-efield); the name returns

`beams.model.kind: short_dipole` is a built-in analytic **full-efield** crossed
dipole pair fixed to the ground (owner decision D01 item 4): unequal and
non-orthogonal feeds off the principal planes, no external FITS file. The name
was used before by a removed *scalar* beam type (removed with `AntennaType`;
see the changelog entry listing `airy`, `cosine`, `exponential` and
`short_dipole`);
the new one is a different model. It needs linear receptors and a `fixed` or
unspecified mount, is never rotated by `receptors.frame`, refuses `squint`,
`surface_error` and `aperture_physics`, and is refused by `mmode`. See
`docs/user_guide/beam_models.rst`.

### Parallactic angle and mount types (superseded by the receptor frame above)

`jones.P` was implemented. Two earlier rejections are gone, and two new ones
replace them.

Gone: receptor resolution rejected **every** antenna whose `mount_type` was not
`fixed`, with a message that named a tier rather than a fix, so an ordinary
alt-azimuth array could not be simulated at all. It also rejected a non-zero
`feed_rotation_deg` combined with an enabled parallactic-angle term. Both are
removed. The static feed rotation and the field rotation now compose:
`C_p P_p = M(basis) R(chi_p + alpha_p)`, where
`alpha_p = eta_p psi_p + nu_p el`. Ordinary alt-az has `alpha_p=psi_p`;
Nasmyth right/left retain the signed elevation term.

New, and both raised by `UnsupportedMountTypeError` during Jones resolution,
before any beam or sky is loaded:

```text
antenna 3 has mount_type=phased, which the parallactic-angle term does not
model; supported mounts are alt-az, equatorial, fixed, alt-az+nasmyth-l,
alt-az+nasmyth-r.
```

```text
antenna 3 has mount_type=alt-az, whose feeds rotate with the sky; enable
'jones.P' or the simulation would silently treat it as a fixed mount.
```

The second is the replacement for the removed blanket rejection, and it names
the fix rather than a tier. Conversely, `jones.P` on an array where no antenna's
feeds rotate — every `fixed`, every `equatorial`, or an instrument source that
carried no mount metadata — is rejected as an identity, like every other term
that cannot change the visibilities.

Only a pyuvdata dataset source carries mount metadata; a layout file has no
column for one, and an unspecified mount is the `fixed` case. For a layout-file
configuration the optional `P` contribution is therefore the identity and its
mount handling is unchanged. This does **not** preserve earlier polarized
linear values or `scientific_sha256`: the always-present receptor matrix `C`
changed independently to the east-X permutation.

### The canonical chain order changed: `P` moved sky-side of `C`

The canonical factorization is now

```text
J_p = H_p G_p B_p Rc_p Kd_p X_p D_p C_p E_p P_p T_p Z_p     (K applied separately)
```

Earlier releases placed `P` between `D` and `C`, in the
earlier factorization. That is wrong for a circular receptor: a field rotation acts on
the incoming field in the linear topocentric frame, so the physical composite is
`M(basis) R(chi_p + alpha_p) = C R(alpha_p)` and `R(alpha_p)` belongs
sky-side of `C`. Under the old order the `(R, L)` pair would be mixed by a real
2x2 rotation, when `S R(alpha_p) S^H = diag(e^-i alpha_p, e^+i alpha_p)` says
the correct effect is a pair of opposite phases.

This affects only runs with `jones.P` enabled, which could not exist before it
was implemented, so no stored result changes. Every other term keeps its position.

### Removed Jones classes

Twenty-six exported Jones classes were removed before v1.0. Every one of them
returned the 2x2 identity for every input, so importing one and adding it to a
chain changed nothing and reported nothing. The table gives the replacement for
each; where the replacement is a field, it lands with the slice that implements
the owning term.

| Removed | Replacement |
| --- | --- |
| `GeometricPhaseJones` | `geometric_phase()`, a module-level function — K is per-baseline and was never a chain term |
| `TimeVariableGainJones` | a `time_model` field on `GainJones` |
| `ElevationGainJones` | an `elevation_curve` field on `GainJones` |
| `PolynomialBandpassJones` | `BandpassJones` with `model.kind: polynomial` |
| `SplineBandpassJones` | `BandpassJones` with `model.kind: spline` |
| `RFIFlaggedBandpassJones` | no replacement; flagging is a data-quality product, not a voltage-domain Jones factor |
| `IXRLeakageJones` | `PolarizationLeakageJones` with `d_terms.kind: ixr` |
| `MuellerLeakageJones` | `PolarizationLeakageJones`; a Mueller matrix is a derived 4x4 view of the same 2x2 Jones |
| `BeamSquintLeakageJones` | the beam subsystem; squint is a beam property, not a D-term |
| `FieldRotationJones` | `ParallacticAngleJones`, which is direction-dependent and subsumes it exactly; select it with `receptors.frame: az_za` (formerly `jones.P`) |
| `VLBIFeedRotationJones` | the per-antenna `mount_type` carried by the resolved instrument, which `ParallacticAngleJones` reads (`alt-az+nasmyth-l` and `alt-az+nasmyth-r` included) |
| `TurbulentIonosphereJones` | no replacement; stochastic screens are out of scope |
| `GPSIonosphereJones` | no replacement; RadioSim has no IONEX reader |
| `SaastamoinenTroposphereJones` | `TroposphereJones` with `zenith_delay.kind: saastamoinen` |
| `TurbulentTroposphereJones` | no replacement; stochastic screens are out of scope |
| `TroposphericOpacityJones` | the `opacity` sub-block of `TroposphereJones` |
| `FaradayRotationJones` | `IonosphereJones`, which owns ionospheric Faraday rotation; intrinsic source RM is already applied by the sky model |
| `DifferentialFaradayJones` | a per-antenna RM offset field on `IonosphereJones` |
| `WPhaseJones` | no replacement; the direct-sum RIME already carries `w(n-1)` exactly, so a W term would double-count |
| `WProjectionJones` | no replacement; w-projection is an imaging gridding kernel, not a forward-model factor |
| `WidefieldPolarimetricJones` | `ParallacticAngleJones` to leading order; the exact wide-field projection additionally needs a non-scalar beam |
| `ElementBeamJones` | no replacement; a station element beam belongs inside the beam system |
| `ArrayFactorJones` | no replacement; same |
| `DifferentialBeamJones` | per-antenna beam pointing offsets in the beam system, plus the existing per-antenna diameters and FITS beams |
| `FringeFitJones` | no replacement; fringe fitting is a calibration solution, and its forward-model content is `G` x `Kd` x a phase rate |
| `CrosshandPhaseJones` | renamed `CrosshandJones` |
| `CrosshandDelayJones` | `CrosshandJones`, which carries both the constant phase and the linear delay |
| `FrequencyDependentLeakageJones` | `PolarizationLeakageJones`, which is frequency-capable by construction |

The nineteen names that remain are exported by `radiosim.core.jones`. Each term
declares `term_status`, and every one of them now reads `"implemented"`: the
`"planned"` state existed only while the term set was incomplete, and no exported
class is in it. `radiosim.core.jones.faraday`, `radiosim.core.jones.wterm` and
`radiosim.core.jones.element_beam` no longer exist as modules.

Twenty-six exported Jones classes were removed in total, and the table above
names the replacement for each.

The solver and simulator `jones_config=` parameter was removed with them. It was
an untyped dictionary, hard-coded to `None` at the only production call site, and
every term it could enable was one of the identity stubs above. A typed `jones:`
configuration section replaces it.

### The Jones evaluation contract is batched

A term used to be asked for one direction at a time, or for all sources through
a second method with a different signature. Both are gone; there is one
keyword-only batched method per contract.

| Removed | Replacement |
| --- | --- |
| `JonesTerm.compute_jones(...)` | `JonesTerm.compute_jones_batch(...)`, keyword-only, returning `(n_dir, 2, 2)` for a direction-dependent term and `(1, 2, 2)` for a direction-independent one |
| `JonesTerm.compute_jones_all_sources(...)` | the same `compute_jones_batch`; the batch *is* all directions |
| `JonesChain.compute_antenna_jones(...)` | `JonesChain.compute_antenna_jones_batch(...)`, or the shared `evaluate_antenna_jones(...)` both solvers call |
| `JonesChain.compute_antenna_jones_all_sources(...)` | as above |
| `JonesChain.compute_baseline_visibility(...)` | no replacement; the solvers own baseline assembly |
| `JonesBaselineTerm.compute_baseline_term(...)` | `JonesBaselineTerm.compute_baseline_factor(...)`, batched |

Directions arrive as a `DirectionBatch` (`radiosim.core.jones.directions`),
which carries the horizontal and equatorial descriptions of one `(time,
frequency)` step. A subclass that implemented the old methods will fail to
instantiate rather than silently do nothing: both batched methods are
`@abstractmethod`.

## Point-source spectra: sampled-table polarization, piecewise power laws, polarization tables (2026-12-03)

- A `PointSpectrum` without Q/U (or V) on a source whose reference Q/U (or V)
  is nonzero is refused unless it states
  `polarization_from_reference="fractional"` (Q, U, V at the reference
  polarized fraction of the table's Stokes I, rotation measure applied).
  Before, those values stayed fixed in Jy; that reading is gone. To keep a
  polarization that does not follow Stokes I, give explicit tables, for
  example with `PointSpectrum.from_polarization_fractions(...)`.
- The `fractional` source needs a table channel within 1 Hz of its reference
  frequency, a positive Stokes I there, and a scalar `flux` equal to that
  table value.
- A nonzero rotation measure on a source whose table Q or U is nonzero is
  refused: remove it (the table is as observed) or build the table from
  intrinsic fractions with `from_polarization_fractions`.
- The statement is refused where nothing depends on it; `masked()` drops it
  when no kept source needs it.
- `evaluate_point_flux_at_freq` and the point-to-HEALPix conversion inputs no
  longer substitute the reference Q/U/V for a missing table: a nonzero one
  raises. Pass the payload's `as_source_arrays()` (which makes a `fractional`
  table explicit) or call `PointSourceData.with_explicit_polarization()`.
- `SourceArrays` has two new keys, `piecewise` and `polarization_table`;
  code that builds the dictionary by hand adds them (`None` when unused).
- New: `PointSourceData.piecewise` (`PointPiecewiseSpectrum`),
  `PointSourceData.polarization_table` (`PointPolarizationTable`),
  `PointSourceData.sampled_at(frequencies)`, and
  `SpectralType.PIECEWISE_POWER_LAW`. A piecewise source's `spectral_index`
  must equal its reference segment's index. `to_pyradiosky` and `write_bbs`
  refuse these forms; `save_skyh5`/`load_skyh5` keep them. `mmode` evaluates
  them with the same evaluator (see the m-mode section of 2026-12-03).

## Rayleigh-Jeans conversions round once and check their inputs (2026-12-03)

Every Rayleigh-Jeans conversion between jansky and kelvin multiplies by one
factor computed exactly and rounded once, so converted values change in their
last bits (see the changelog for the measured sizes). Callers see three API
changes:

- A frequency or solid angle that is not finite and positive raises
  `ValueError` in `rayleigh_jeans_factor`, the new
  `rayleigh_jeans_kelvin_per_jansky`, `flux_density_to_brightness_temp` and
  `brightness_temp_to_flux_density` (the converters check in their
  Rayleigh-Jeans branch; their Planck branch is unchanged). In particular,
  K to Jy at a zero frequency or a zero solid angle used to return 0 Jy and
  now raises; Jy to K there used to return `inf`. Pass a channel frequency and
  a pixel area, or skip the conversion for an empty selection.
- `ParsedBrightnessUnit` is built with `exact_scale=ExactScale(...)` instead of
  `scale=`; `scale` is now a read-only property, the exact scale rounded once.
- `surface_brightness_to_kelvin(..., scale=)` takes an `ExactScale` (pass
  `parsed.exact_scale`), and `healpix_flux_row_to_brightness_temp` gained a
  `scale=` argument of that type for the stored unit.

## Precision presets renamed by content; the phase path is always float64 (2026-12-02)

| Old | New | Content |
| --- | --- | --- |
| (none) | `single` | float32 compute, accumulation, output and sky storage; float64 phase path |
| `fast` | `mixed` | float64 accumulation; float32 compute, output and sky storage |
| `standard` | `double` | float64 everywhere, HEALPix map storage included (`standard` stored maps in float32) |
| `precise`, `ultra` | `extended` | float128 compute, accumulation, output, flux and spectral index; float64 HEALPix maps |

Under every preset and every custom precision the phase path is float64 and has
no key: baseline vectors, stored source positions and their conversion,
direction cosines, the phase argument and the phasor (complex128).

What to change:

- `preset: fast` → `mixed`, `preset: standard` → `double`, `preset: precise`
  or `ultra` → `extended`, in documents, in `SimulationOverrides(precision=...)`
  in `PrecisionInput(preset=...)` and in `resolve_precision(...)`.
  `PrecisionConfig.fast()` and the other old factories no longer exist. Every
  one of these routes rejects an old name with the same message naming its
  replacement; looking up an old factory raises `AttributeError` with it.
- Delete `execution.precision.coordinates` and `execution.precision.jones`, in
  documents, in `PrecisionInput(...)`, `PrecisionConfig(...)` and override
  dicts; each is rejected with guidance. If you set `jones.beam`, set `default`
  instead: the beam is evaluated at the `default` precision.
- Delete `execution.precision.sky_model.source_positions`; positions are always
  float64.
- `extended` differs from the old `precise` in that compute and output are now
  float128 too (as in the old `ultra`), so a BeamFITS beam refuses it; for
  float64 compute with float128 accumulation write a custom precision:
  `{default: float64, accumulation: float128, output: float64,
  sky_model: {flux: float64, spectral_index: float64, healpix_maps: float64}}`.

The sum over sources (and over HEALPix pixels) runs at the `accumulation`
precision on every backend: the phasor is formed in float64 and cast to the
accumulation dtype after the exponential. Of the presets this changes only
`single`, whose sum is complex64; it also changes, as intended, every custom
precision with `accumulation: float32`, whose sum was complex128 before. The
error of a float32 sum grows with the number of sources (from 9.4e-7 to 5.3e-6
of the peak on a 20,000-source sky under `single`). `mixed` and `double` were
bit-identical to before on the measured point and HEALPix skies, on NumPy, JAX
and Dask.

Results under `fast` (now `mixed`) change: the phase is now float64. On one
source at 150 MHz the old phase error was 3.1e-3 rad on a 10 km baseline and
3.3e-2 rad on 100 km; it is now at most 2.7e-8 rad.

`double` stores HEALPix maps in float64 where `standard` stored them in float32,
and an omitted `sky_model.healpix_maps` in a custom precision now means float64
too. A HEALPix map therefore takes twice the memory: measured on a 2-channel
NSIDE-256 map from the `extragalactic_point_sources` loader, 12.0 MiB against
6.0 MiB. HEALPix results change by the float32 rounding of the maps (the old
map is the new one rounded to float32; visibility cubes of the characterization
workloads changed by at most 3e-8 of their peak). To keep float32 maps write a
custom precision with `sky_model: {healpix_maps: float32}`. For point-source
skies under `double` the visibilities and `scientific_sha256` are unchanged.
`provenance_sha256` changes for every run, because the recorded precision tree
no longer has the removed keys and names the new preset.

## `jones.T.mapping_function` is required (2026-12-02)

A `jones.T` block without `mapping_function` is now rejected at schema
validation; there is no default. Earlier releases used `niell` silently. Write

```yaml
jones:
  T:
    mapping_function: niell   # or simple
```

to keep the results you had: with `niell` written out, the visibilities,
the `T` term snapshot, `jones_sha256` and `scientific_sha256` are the same as
before, because the snapshot already recorded the default value.

## `jones.Kd` and `jones.X` need `reference_frequency_hz` (2026-12-02)

Every `Kd` and `X` block must now state the frequency its delays are
referenced to; a block without it is rejected at schema validation. To keep
the results you had, write `0.0`: that is the zero-frequency form every
earlier release used, and it gives the same visibilities bit for bit (the
recorded `jones_sha256` and `scientific_sha256` change, because the field is
now part of the term record).

```yaml
jones:
  Kd:
    delay_s: 2.0e-9
    reference_frequency_hz: 0.0
  X:
    phase_rad: 0.3
    delay_s: 1.0e-9
    reference_frequency_hz: 0.0
  value_convention: casa_disk   # required by the X phase
```

`X` needs the field even when it has no delay.

To use delays from CASA calibration tables, set `reference_frequency_hz` to
the table's reference frequency (its spectral window's single channel
frequency) and reverse the sign: a `K` table delay `t` is `delay_s: -t`, and a
`Kcross` table delay `t` with `Xf` phase `theta`, both common to the array, is
`delay_s: -t`, `phase_rad: -theta`. No extra phase table is needed then. A
config that had added a compensating `G` phase for the zero-frequency
reference no longer needs it once the reference matches the table.

hera_sim delays are referenced to zero frequency: write them unchanged with
`reference_frequency_hz: 0.0`.

## Typed complex Jones values need `jones.value_convention` (2026-12-02)

A `jones:` section whose values include any of the following is now rejected
at schema validation until it says which convention they are written in:

- a non-zero `G` `phase_error_rad` (array-wide or in an override);
- a `B` polynomial coefficient or tabulated gain with a non-zero imaginary
  part;
- a non-zero `X` `phase_rad`;
- a `D` `explicit` value or `frequency_polynomial` coefficient with a non-zero
  imaginary part, or an `ixr` model with a non-zero `phase_rad`;
- an `M` matrix entry with a non-zero imaginary part.

To keep the results you had, add one line:

```yaml
jones:
  value_convention: casa_disk
  G:
    phase_error_rad: 0.3
```

`casa_disk` is the convention every earlier release used: the values are used
as typed, and the visibilities are the same as before, bit for bit.
`scientific_sha256` and `jones_sha256` do change for such a run, because the
convention is now part of the recorded configuration.

Choose `pyuvdata` instead when the numbers come from a pyuvdata `UVData`
object, a UVH5 file or hera_sim. RadioSim then conjugates the complex `G`, `B`,
`D` and `M` values and negates the `X` phases before use. It does not convert
delays (`Kd.delay_s`, `X.delay_s`, `Rc.cable_delay_s`) or any `Rc` value: a
hera_sim delay is the same number as `Kd.delay_s`, and a hera_sim reflection
phase is `-Rc.phase_rad`.

A section whose `G`, `B`, `X`, `D` and `M` values are all real is unchanged and
must **not** set the field; setting it there is rejected, because it cannot
change the run.

Values taken from CASA calibration tables are not always written unchanged
under `casa_disk`. `G`, `B` and `Dgen`/`Dfgen`/`DfLLS` values are; `Xf`, `K`
and `Kcross` values and `D` combined with `X` need the conversions listed in
the "value convention" section of `docs/user_guide/jones_terms.rst`.
Leakages from AIPS or MIRIAD have not been measured, and the earlier statement
that they map unchanged is withdrawn.

## HEALPix NSIDE: the maps' own NSIDE unless one is requested

A HEALPix run no longer invents `nside=64` when no source writes one. The
rule (`radiosim.core.healpix_nside`) is: an `nside` the document writes on a
`sky_model.sources` entry is the run's request and is honoured exactly; with
no request, the HEALPix inputs' own NSIDE is used without regridding (a
`pyradiosky_file` / `skyh5_multifile` map keeps its file's NSIDE, and
`kind: gsm2008` and the other diffuse aliases load at their default 32); inputs
at different NSIDEs raise `HealpixNsideConflictError` naming each NSIDE and
the key to set; a sky with no HEALPix input is materialized at 64. Runs that
already worked give bit-identical results.

Two things changed for documents that ran before:

- An option *default* is no longer a run-wide request. Previously
  `kind: diffuse_sky` without `nside` (default 64) forced the whole run to 64;
  now 64 is only that source's NSIDE. A document that relied on that default to
  set the materialization grid for *another* source, with a different
  explicitly written `nside` elsewhere, now raises a conflict: write the same
  `nside` on both.
- Two different explicitly written `nside` values under `healpix_map` are
  rejected by `radiosim validate` (`healpix_nside_conflict`). Previously the
  first one silently won when no HEALPix map carried the other. Write one
  value.

## Aperture-physics beams are no longer mirrored through the boresight (2026-12-02)

The `beams.aperture_physics` transform gives each aperture patch at `u` the
factor `exp(+i k s_perp . u)`, the per-element sign of the geometric phase `K`.
It used `exp(-i k s_perp . u)`, so every aperture-physics beam was its
physical pattern mirrored through the boresight: `e_old(s) = e_new(-s)`,
measured to `5.3e-16` or better (max complex difference) on a 60-direction
grid (altitude 30 to 90 deg, azimuth every 30 deg, 14 m dish, 150 MHz) for
each of 22 pupil, blockage, leg and Zernike configurations. An excess path that
grows toward North now steers the beam North; it steered it South. The sign is
fixed, not a setting, and the surface term `exp(-i 4 pi h / lambda)` is
unchanged.

Who is affected:

- **Anyone with an odd-`m` Zernike mode** (coma `m = +-1`, trefoil `m = +-3`,
  or any other odd `m`; measured for `Z_3^{+-1}`, `Z_3^{+-3}` and `Z_5^1`) in
  `zernike_surface`. The beam pattern moves to the opposite
  side of the boresight: on the grid above, `|e|` changed by up to 0.20 for
  0.1 m of coma and 0.13 for 0.1 m of trefoil. Visibilities and the Ruze
  power diagnostic change accordingly. An authored surface map that was tuned
  by eye against the old, mirrored beam needs its odd-`m` coefficients negated
  to keep the same beam (exact when the mask is centrally symmetric, because
  negating the odd-`m` terms is the map `h(u) -> h(-u)`); one taken from a physical measurement in the stated
  frame (ground-projected North and East, seen from the sky, azimuth North
  through East) needs no change.
- **Anyone whose blockage mask is not centrally symmetric**, that is not
  unchanged under `u -> -u`: a single leg, a tripod at 0, 120 and 240 deg, or
  an opposed pair of unequal widths. Without a surface map the beam becomes its
  complex conjugate (`|e|` unchanged), which changes a visibility only between
  antennas whose beams differ, for example different diameters. On the grid,
  with a 0.1 central diameter ratio: legs 0.7 m wide moved `e` by up to 0.085
  (tripod); an opposed pair 0.3 m and 0.2 m wide moved it by 0.0061. With a
  surface map as well the amplitude changes too: the 0.7 m tripod with 0.1 m
  of defocus moved `|e|` by 0.023.
- **Not affected beyond round-off**, `5.8e-16` or less in `e` on the grid: a
  central blockage alone, even-`m` Zernike modes only, and centrally symmetric
  leg sets (an opposed pair of equal widths, four equal legs 90 deg apart),
  with or without even-`m` modes. These values are not
  bit-identical, so the result digest of every run with an `aperture_physics`
  block changes. A run without an `aperture_physics` block is untouched.
- **m-mode runs** (`execution.simulator: mmode`) accept `aperture_physics`
  beams and follow the same rules: a 0.5 m coma surface on the SCI-004
  `mmode_point_stokes_i` family (2.5 m uniform aperture, 50 MHz) moved the
  visibilities by up to 0.86 (largest `|V|` 1.85), a 0.5 m defocus surface by
  `1.1e-15`.

Regenerate results of affected configurations. There is no option to restore
the old sign. No characterization pin uses `aperture_physics`, and none moved.

## Aperture-physics beam fingerprints and result digests change (2026-12-02)

The aperture convention record now names the transform sign of the entry
above: `aperture_axes` is `north_east_azimuth_north_through_east_v2` (`v1` was
the mirrored sign). The record enters the fingerprint of every beam with a
`beams.aperture_physics` block, so every such beam gets new assignment,
state, handler and loaded fingerprints and a new `handler_id`, even where its
values agree with the old ones to round-off (a central blockage alone,
even-`m` modes). The beam model `definition_fingerprint` does not carry the
block and does not change. Beams without an `aperture_physics` block keep
every fingerprint byte for byte (measured on analytic models, a surface error,
the Ruze diagnostic, a pointing offset and a shared FITS beam).

Who is affected:

- **Anything that compares or caches beam fingerprints** of an
  aperture-physics beam: a stored fingerprint no longer matches a new run of
  the same configuration. That is the intent: a result made with the old sign
  must not look like one made with the new sign.
- **Result digests.** The handler `scientific_fingerprint` enters
  `scientific_sha256`, so the digest of every run with an `aperture_physics`
  block changes, in `rime` and in `mmode`, while the visibilities themselves
  do not change. Measured on `rime` (a uniform 14 m aperture with a 0.15
  central blockage): `e2fa802e…` became `11c39089…`, visibilities
  byte-identical. Measured on `mmode` (the SCI-004 `mmode_single_scalar_mode`
  family, 2.5 m dish at 50 MHz, with a uniform taper and a 0.15 central
  blockage): `e0609f1e…` became `43cd53ff…`, visibilities byte-identical.
  Every `aperture_physics` beam that m-mode runs is affected: today that is
  every such beam, and once m-mode refuses support legs and Zernike surfaces
  it is a central blockage alone.

Regenerate stored digests or fingerprints of affected runs; there is no option
to keep the old ones. No governed m-mode file changed, and no characterization
pin uses `aperture_physics`.

## `radiosim validate` runs the data-free setup checks; `init` writes a runnable template (2026-11-26)

- `radiosim validate` now exits 1 for documents it used to accept and a run
  then rejected: identity `jones:` blocks, unknown antennas in
  `receptors.overrides` or `instrument.diameter_overrides`, an empty baseline
  selection, the m-mode public-scope rules the document decides (HEALPix or
  hybrid representation, a nonempty `jones:` section, `beams.squint`, a
  `uvbeam_peak_common_v1` FITS beam), `beams.squint` feeds outside the receptor
  basis or offsets with no real displacement at some channel, and an
  unimplemented plot renderer. The messages are the ones a run prints.
- Its success line changed from "Configuration is valid" to "Configuration is
  valid as a document: it passed the data-free checks listed below", followed by
  `Checked:` lines and a "Not checked" list. A script that matched the old line
  exactly must match the new one.
- `validate` now reads the local antenna layout the document names (it used
  to check only that the file exists). It does not read `uvfits` or
  `measurement_set` instrument datasets or a network `known_telescope`; it
  lists those as not checked.
- `radiosim init` writes `antenna_layout.txt` beside the template as well, and
  asks before overwriting it. The template now saves its result
  (`save_results: true`, `output/starter/visibilities.h5`), runs offline, and
  uses three channels and two integrations.
- `create_default_config(path)` returns `DefaultConfigFiles(config_path,
  layout_path, result_dir)` instead of `None`.
- `Simulator.preflight()` is new: it returns a `PreflightReport` of the setup
  steps that need no data, the failures, the checks a failure withheld, and
  what a run still builds or reads. A later `setup()` reuses what it
  resolved. `radiosim.core.beam.runtime.check_beam_plans` runs the beam rules
  `load_beam_system` applies before its first handler.

## Reference frequency of synthetic sources (2026-12-01)

A spectrum needs the frequency at which its flux is defined. What changes:

- **`PointSourceData` (and `create_from_arrays`, `create_test_sources` and
  every loader that builds one) refuses a source** with a nonzero spectral
  index or spectral coefficient, or a nonzero rotation measure and a nonzero
  Stokes Q or U (at the reference or in a sampled spectrum), and no positive,
  finite `ref_freq`. A rotation measure on a source whose Q and U are 0 at every
  frequency rotates nothing; that source needs no reference frequency and keeps
  its rotation measure as stored (decision D09 item 1). It kept such a source and gave it a flat, unrotated spectrum, or
  one anchored at the first observing channel: in a sky of several entries, in
  HEALPix form, or under `mmode`. Pass `ref_freq` or `reference_frequency`.
  BBS rows are refused too, with the file and line in the message, when they
  have a nonzero `SpectralIndex`, or a `RotationMeasure` with a nonzero Q or U
  (also when Q and U are given as a nonzero `PolarizedFraction` and an angle,
  or at a `ReferenceWavelength`), and no positive `ReferenceFrequency` in the
  row or as the format line's default. In the numeric layout of a file without
  a format line the seventh column is the reference frequency, and the same
  rule holds for it. A `RotationMeasure` with Q = U = 0, or with a
  `PolarizedFraction` of 0, loads without a reference frequency, in every
  form; DP3 refuses the form with explicit `Q = 0, U = 0` and neither a
  reference frequency nor a wavelength, which fix 25 refused too. A BBS row
  with neither a spectral index nor a reference frequency loads flat (it was
  stored with an index of -0.7).
- **A `pyradiosky_file` component with a nonzero `spectral_index` and a
  `reference_frequency` of 0 Hz is refused** by `PointSourceData`. The message
  names no file: its row numbers count the components kept after the flux cut
  and the region filter, not the file's components. `reference_frequency_hz`
  does not fill such a component; write its reference frequency into the file.
- **Writing a flat synthetic sky to BBS needs `reference_frequency_hz`.**
  `write_bbs` refuses a source without a reference frequency unless
  `reference_frequency_hz` is given, and a flat `test_sources` sky (the default,
  also of `radiosim simulate`) has none.
- **`test_sources` takes `reference_frequency_hz`** in a configuration and in
  `load_test_sources` (it was a Python-only `reference_frequency`). Config
  validation requires it with a nonzero `spectral_index`.
- **The default spectral index is 0** in `test_sources`,
  `create_test_sources` and `create_from_arrays` (it was -0.7). To keep a
  slope write, for example, `spectral_index: -0.7` and
  `reference_frequency_hz: 150.0e6`. The default sky of `radiosim simulate`
  and of the `radiosim init` template is flat.
- **`flux_min` and `flux_max` are given together or not at all.** One without
  the other was ignored in favour of 1 to 10 Jy. `realistic_foreground` passes
  its flux floor as `flux_min`, so `bright_catalogs: test_sources` needs
  `bright_catalog_kwargs: {flux_max: ...}`, and `reference_frequency_hz` for
  the frequency of that floor.
- **Arguments of `create_test_sources` through Python.** It refuses a
  `reference_frequency` that is not positive and finite, a non-finite `dec_deg`, a `dec_deg` outside [-90, 90] with
  `distribution="uniform"`, and a negative or non-finite `dec_range_deg` with
  `distribution="random"`.
- **Random declinations move by rounding**, and in a narrow band at a pole by
  much more; right ascensions and fluxes for a seed do not change.
- Removed parameters: `ref_frequency` of `materialize_healpix_model`,
  `combine_healpix` and the internal combine functions,
  `reference_frequency` of `PointSourceData.as_source_arrays`, and `fallback`
  of `per_source_reference_frequencies`. `concat_point_sources` renames
  `reference_frequency` to `conversion_frequency`. A combined model's
  `reference_frequency` is the one its point sources with a reference share, or
  `None`;
  it was the `frequency` given to `prepare_sky_model`.

Characterization: the eight `osx-arm64-py311` and `osx-arm64-py312` cells of
`configs/config.yaml` in `tests/characterization/test_tier6_current_behavior.py`
are re-measured, each in two fresh processes. The tables hold no cell of
another platform, and none could be measured.

## Stated frequencies and test-source arguments (2026-12-03)

- **`materialize_point_sources_model(lossy=True)` needs a stated channel.**
  With no `frequency` and no model `reference_frequency`, a map of several
  channels is refused; it read the first channel. Pass `frequency=` (Hz), to
  `prepare_sky_model(..., allow_lossy=True)` as well. A map of one channel
  needs nothing, and a frequency that is not positive and finite is refused
  (`0` used to mean "not given").
- **No model-level reference frequency stands in for a row's.**
  `per_source_reference_frequencies(point)` returns each row's own value and
  no longer takes `model_reference_frequency`. Under D09 such a row is flat
  and nothing reads its reference, so no flux changes; what changes:
  - combining models keeps 0 Hz on such rows (they took their model's
    `reference_frequency` when no row of that model had one), so a combined
    model's `reference_frequency` is the one its rows with a reference share;
  - `SkyModel.with_reference_frequency` re-anchors a sky whose rows have no
    reference frequency, leaving their fluxes unchanged (it refused one without
    a model `reference_frequency`);
  - `write_bbs` gives a source without a reference frequency the format line's
    value, which is `reference_frequency_hz` or else the model's
    `reference_frequency`. It refused such a source when another source had a
    reference frequency, and wrote the model's frequency even where
    `reference_frequency_hz` was given.
- **`create_test_sources` and `load_test_sources` check their arguments as
  config validation does.** `num_sources` must be an integer of at least 1
  (`0` gave an empty sky); `flux_range` must be two finite, non-negative bounds
  with `low <= high` (reversed bounds gave a ring with descending fluxes or a
  numpy error; NaN or infinite bounds gave NaN fluxes in a ring; a third value
  was ignored). `load_test_sources` refuses `flux_min > flux_max`.
- **Random declinations in a band that crosses the equator move by rounding.**
  Draws in other bands, and right ascensions and fluxes, do not change for a
  seed.
- `to_pyradiosky` has no 100 MHz fallback any more; it could not be reached,
  since every point source carries its own reference frequency.

## Bright-source subtraction measures what detection leaves (2026-12-03)

- Candidates whose fitting patches share a pixel are fitted together, so every
  map with such candidates changes, and the gate can decide differently for
  them. A candidate alone is fitted as before: in 576 maps of isolated
  sources the output maps were bit-identical to the previous release.
- In automatic detection the report measures the flux left on the finished
  map instead of inferring it from the fit, so statuses change: a source the
  fit's baseline had absorbed is now `INCOMPLETE` (`flux_left`), and a fit
  that ended on its width bound with less than `flux_limit_jy` left is now
  counted removed. `prepare_sky_model` refuses the first beside a catalogue
  and accepts the second.
- Automatic detection (`catalog=None`) needs `flux_left_radius_sigma`, the
  radius in fitted sigmas of the disc the flux left is measured over; there is
  no default, and a run with a catalogue rejects it. The tests and the
  changelog's samples use 5. `SourceSubtractionReport` has a required
  `flux_left_radius_sigma` field (`None` for a catalogue run); code that builds
  a report by hand must pass it, and a report saved without it does not load.
- `UnremovedSource.reason` has a new value, `"unmeasured"`, for a detected
  candidate whose flux left cannot be measured (the measuring disc would reach
  beyond 60 degrees, as at NSIDE 4 for a fit on the width bound). Code that
  switches on `UNREMOVED_REASONS` must handle it.
- `check_physical_disjointness` (and so `prepare_sky_model`) refuses a
  catalogue beside a `per_channel`-subtracted map when its
  `flux_completeness_jy` starts above the lowest per-channel threshold scaled
  to its frequency. Lower the catalogue's floor; the combine cuts it per
  channel, so nothing is counted twice.
- `realistic_foreground_sky` with a template subtracted under
  `gate_mode="per_channel"` now requires `bright_catalog_flux_min_jy` to be at
  most the lowest per-channel threshold scaled to the catalogue's frequency,
  where it used to require it to be at least the threshold scaled from the
  threshold frequency. Templates subtracted under `"reference"` (every
  registered one) are checked as before.

## Bright-source subtraction states its inpainting method (2026-12-02)

- `subtract_bright_sources(...)` needs `inpaint_method` whenever
  `inpaint_mask_sigma > 0` (the default 3): `"minimum_curvature"`,
  `"harmonic"` (with `inpaint_lmax`, from 0 to `3 * nside - 1`) or
  `"fitted_background"`. There is no default. With `inpaint_mask_sigma=0` no
  `inpaint_*` argument is accepted.
- The old fill (whole-channel mean seed, 80 iterations, no convergence error)
  is gone, so every inpainted map changes. To stay closest to the old method,
  `"harmonic"` is its repaired form; the changelog's real-map comparison gives
  the size of the change for each method.
- `inpaint_max_iterations` and `inpaint_rtol` now default to 1000 and 1e-6 and
  belong to `"harmonic"` only; passing them with another method raises.
- A fill that fails raises `InpaintError` (a `ValueError`): a hole with no known
  pixel around it, a harmonic fill that does not converge (lower
  `inpaint_lmax` or raise `inpaint_max_iterations`), a harmonic fill on a map
  with non-finite pixels, or a fill that takes a channel that was positive at
  every finite pixel to zero or below.
- `SourceSubtractionReport` has a required `inpaint` field (`InpaintSettings`
  or `None`); code that builds a report by hand must pass it. A map subtracted
  with `inpaint_mask_sigma=0` records `source_subtraction_method="gaussian_fit"`.
- `prepare_sky_model` raises when a point catalogue is combined with both a
  `per_channel`-subtracted map and a `reference`-subtracted map; combine each
  map with its own catalogue.

## Bright-source subtraction states its gate mode (2026-12-01)

- `subtract_bright_sources(...)` needs `gate_mode="reference"` or
  `gate_mode="per_channel"`. In the changelog's samples, `"reference"` with
  every source above the threshold in every channel gave the previous maps
  apart from the exact FWHM-to-sigma factor, whose effect depends on the map
  (NSIDE 32, 5 K, with the fill of that time): up to 3.8e-4 K under `standard`
  over eight draws of three positions from `default_rng(11)`; under `precise`
  the figure depends on round-off in how the map is built (1.4e-3 K in one
  construction, 4.7e-5 K in another). A
  candidate that fails the gate is now left untouched; it used to be
  inpainted.
- A source above the threshold at `frequency_hz` is removed in every channel
  under `"reference"`, including channels where it is fainter. In automatic
  detection those channels used to be skipped by the subtraction and inpainted.
- `source_subtraction` can be the new `INCOMPLETE`, which `prepare_sky_model`
  refuses beside a catalogue by default. Read
  `provenance.source_subtraction_report` for the sources it names; correct the
  catalogue, raise `max_sources`, or enlarge `patch_radius_rad`. A detected
  source reported `width_at_bound` is wider than the fit can follow (FWHM 5
  pixels); subtract it with a catalogue. `ABOVE_THRESHOLD` from automatic
  detection is not proof that less than `flux_limit_jy` is left (the changelog's
  known limits give the sizes for each inpainting method, up to 33.6 Jy left at
  a 10 Jy limit in its sample); check the residual, or use a catalogue, before combining such a map
  with a catalogue of the same sources. To declare a
  status you established yourself, replace it together with
  `source_subtraction_report=None`.
- An empty or HEALPix-only `catalog` raises `ValueError`. Pass `catalog=None` for
  automatic detection.
- `frequency_hz` must be a channel of the map within `frequency_tolerance_hz`
  (1 Hz by default); there is no nearest-channel fallback. A catalogue with a
  sampled `PointSpectrum` must hold every channel of the map.
- A `SkyProvenance`, or a YAML `provenance_override`, that declares
  `above_threshold` must state `source_subtraction_gate_mode`. A template
  subtracted at one frequency is `reference`:

  ```yaml
  provenance_override:
    source_subtraction: above_threshold
    source_subtraction_threshold_jy: 2.0
    source_subtraction_freq_hz: 408.0e6
    source_subtraction_gate_mode: reference
  ```

  skyh5 files whose saved provenance declares `above_threshold` without a gate
  mode no longer load; regenerate them.
- `provenance.notes` of a subtracted map is worded differently, and is written
  when no candidate was found as well.
- Combining a `per_channel` map with a point catalogue changes the catalogue: it
  is cut per channel and carries a `PointSpectrum` on the map's channels.

## Random test sources are uniform on the sphere (2026-11-26)

`test_sources` with `distribution: random` (`create_test_sources(...,
distribution="random")`) draws declination uniform in `sin(dec)` inside its
band `[max(-90, dec_deg - dec_range_deg), min(90, dec_deg + dec_range_deg)]`,
so sources are uniform per unit solid angle. It drew declination uniform in
degrees, which over-populated the band edge nearer a pole: per steradian, the
default band (-40 to -20 deg) held `cos(20)/cos(40) = 1.23` times as many
sources at -40 deg as at -20 deg. What changes:

- **Declinations change for every seed**, and every visibility and fingerprint
  of a random-mode sky with them. Sample: seed 20261126, 10^6 sources. Full
  sky (`dec_deg: 0`, `dec_range_deg: 90`), fraction with `|dec| > 60` deg
  against the exact 0.133975: 0.333324 before, 0.134110 after. Default band,
  10 equal-solid-angle bins: largest bin deviation 10.7% before, 0.43% after;
  chi-square (9 dof) 3452 before, 6.5 after.
- **Right ascensions and fluxes for a seed are bit-identical.** The generator
  still takes one right-ascension, one declination and one flux draw of `n`
  values each, in that order, from `numpy.random.default_rng(seed)`; only the
  mapping of the declination draw changed.
- **`distribution: uniform` (the default ring) is unchanged**, bit for bit.

There is no option to restore the old law. Regenerate random-mode skies and
their visibilities.

Characterization: `configs/config.yaml` (seed 42) and
`configs/receptor_circular_example.yaml` (seed 7) use random mode. Their
`_SHIPPED_CONFIG_FINGERPRINTS`, `_SHIPPED_CONFIG_CUBE_DIGESTS`,
`_SHIPPED_CONFIG_PRE_TAPER_FINGERPRINTS` and
`_SHIPPED_CONFIG_PRE_TAPER_CUBE_DIGESTS` cells in
`tests/characterization/test_tier6_current_behavior.py` are re-measured on
`osx-arm64-py311` and `osx-arm64-py312`, each in two fresh processes. The
`linux-64-py311` and `osx-64-py311` cells of
`_SHIPPED_CONFIG_PRE_TAPER_CUBE_DIGESTS`, harvested from CI, are dropped for
both configurations and fail closed. To restore one, run
`test_shipped_default_config_pre_exact_taper_ablation` and
`test_shipped_circular_receptor_config_pre_exact_taper_ablation` on that
platform, take the measured `raw cube sha256` from the failure message, check
that it is byte-stable across two runs, and record it as a new observation.
The earlier values are void. No other pin moved.

## skyh5 Stokes U, temperature laws and the conventions record (2026-12-04)

Owner decisions D04 and D11 fix what a skyh5 file means. Every change below is
breaking.

**Stokes U is IAU North through East in the file frame's (North, East) basis
on every route.** The native polarization route (`save_skyh5` / `to_pyradiosky`
on a HEALPix map carrying `polarization_materialization`, for example a
polarized `pysm3` map or any source with a `tangent_polarization_frame` block)
wrote `-U`; it now writes `U` unchanged, as the point and plain HEALPix routes
always did. pyradiosky's `coherency_calc` reads stored U as IAU, so the same sky
now reaches pyradiosky and pyuvsim with the same linear polarization from every
route.

| | Before | Now |
|---|---|---|
| Native profile name | `pyradiosky_1_1_0_theta_phi_v1` | `pyradiosky_1_1_0_file_ne_iau_v2` |
| Native file schema | `radiosim-native-skyh5-v1` | `radiosim-native-skyh5-v2` |
| Native profile signs (I, Q, U, V) | `[1, 1, -1, 1]` | `[1, 1, 1, 1]` |
| Native U written to the file | `-U` | `U` |
| `pyradiosky_file` / `skyh5_multifile` on a native file | U negated, frame dropped, channels sorted | U as stored, canonical tangent frame attached, saved channel order kept when no `frequencies` are given |
| A native file written before this change | read | refused with `RetiredNativeProfileError` (a `ValueError`) by all three readers |

Native materialization IDs, transfer IDs and payload digests change with the
profile name. A native file written before this change cannot be repaired in
place, because the old record binds the old words: load the source data again
and write the file with this version of `save_skyh5`. A file from another tool
whose U runs North through West is still read with
`tangent_polarization_frame.position_angle: north_through_west`.

**Every skyh5 file RadioSim writes carries `radiosim_skyh5_conventions`**, a
JSON root attribute stating the U convention, the pyradiosky version that
reading was validated against (`1.1.0`), the writer's pyradiosky version, that
stored kelvin are Rayleigh-Jeans, and the model's Stokes-I label. All three
readers check it and refuse a record they do not read exactly. A file without
the record (another tool, or RadioSim before this change) is read as before.

**A skyh5 file's kelvin are Rayleigh-Jeans.** `brightness_conversion` on
`pyradiosky_file` and `skyh5_multifile` is no longer overridden to
`rayleigh-jeans` for polarized maps (that override reached every map, since a
skyh5 file always stores four Stokes rows):

| | Before | Now |
|---|---|---|
| `brightness_conversion: planck` (per source or global) | ignored, INFO log | Stokes I held as the Planck temperature of the same intensity; `T > 0` required |
| `save_skyh5` of a `planck` map | Planck kelvin written as if Rayleigh-Jeans (1.204x too bright at 20 mK, 150 MHz) | the Rayleigh-Jeans temperature of the same intensity is written; the label goes into the record |
| `load_skyh5` of that file | `rayleigh-jeans`, Planck numbers | `planck`, the Planck temperature restored |
| `pyradiosky_file` of a native file under `planck`, then `save_skyh5` | loaded `rayleigh-jeans` without the native identity; saved through the plain route | loaded `planck` with the native identity; saved through the native route as Rayleigh-Jeans kelvin with the identity bound afresh; `load_skyh5` returns `planck` with an identity of the Planck words, so the identity changes on the round trip |
| `save_skyh5` of a native loader result taken with an option, at `single` precision, or from `skyh5_multifile` | saved through the plain route, without the identity | saved through the native route (float32 widened exactly to float64); `load_skyh5` returns the identity |
| All-zero Q/U/V rows | attached as zero cubes (4x memory) | dropped: Q and U together when both are zero, V on its own |

A `load_skyh5` call whose `brightness_conversion` differs from the recorded
label is refused; use `load_pyradiosky_file` to hold the map under another
label.

**New inputs** on `pyradiosky_file` and `skyh5_multifile`:
`file_temperature_law` (`rayleigh_jeans` when not written, `thermodynamic`,
`k_cmb`) and `cmb_temperature_k` (required with `k_cmb`, refused otherwise).
`thermodynamic` reads a file's Stokes I as Planck temperatures; `k_cmb` reads
all four Stokes parameters as linearised CMB-anisotropy kelvin. Both are
refused on a file RadioSim wrote, on a `Jy/sr` file and on point-source files.

```yaml
sky_model:
  sources:
    - kind: pyradiosky_file
      filename: cmb_anisotropy.skyh5
      file_temperature_law: k_cmb
      cmb_temperature_k: 2.7255
```

## Sky regions are named shapes (2026-12-03)

The `box` region is retired: its `width_deg` read either as a span of right
ascension or as an angle on the sky. `cone` is renamed `sky_circle`, and a
region now always names its shape. A region that uses an old name, or no
`shape`, is refused with the names of the replacements.

| Before | Now |
| --- | --- |
| `shape: cone` (or no `shape`), `center_ra_deg`, `center_dec_deg`, `radius_deg` | `shape: sky_circle`, same fields |
| `shape: box`, `center_ra_deg: a`, `center_dec_deg: d`, `width_deg: w`, `height_deg: h` (a span of RA, as RadioSim used it) | `shape: coordinate_range`, `ra_min_deg: a - w/2`, `ra_max_deg: a + w/2` (each taken modulo 360; `0` and `360` for a full circle), `dec_min_deg: d - h/2`, `dec_max_deg: d + h/2` (cut at -90 and 90) |
| a box meant as an angle on the sky | `shape: sky_rectangle`, `center_ra_deg`, `center_dec_deg`, `width_deg`, `height_deg` (each below 180) |
| `SkyRegion.cone(ra, dec, r)` | `SkyRegion.sky_circle(ra, dec, r)` |
| `SkyRegion.box(ra, dec, w, h)` | `SkyRegion.coordinate_range(ra - w/2, ra + w/2, dec - h/2, dec + h/2)` (wrapped and cut as above) or `SkyRegion.sky_rectangle(ra, dec, w, h)` |
| `ConeRegion`, `BoxRegion` | `SkyCircleRegion`, `CoordinateRangeRegion`; `SkyRectangleRegion` is new |

The coordinate range is the old box's meaning, and in the measured cases (the
16 seeded region-draw pins, the WENSS and NVSS request fixtures) its draws,
pixels and VizieR requests are identical to the box's; its area and cover are
computed from the bounds, so they can differ from the box's in the last bits.
One difference: a range whose declination bound is a pole now holds that pole
at every right ascension, where the box kept only the pole points of
its right-ascension span. A range cannot extend across a pole (the old box was
cut there); use `sky_rectangle` for a region that does. A range has no width
limit of 360 to clamp: give `0` and `360` for every right ascension.

At a bound itself the range and the box can differ in the last bit: the range
compares a source's radians with `np.radians` of each bound, where the box
converted the source back to degrees. A source placed with `np.radians(60.0)`
on a declination bound of 60 is now inside; the box lost it, since
`np.degrees(np.radians(60.0))` is 59.99999999999999. `360` to `0` is refused,
and `SkyRegion.sky_circle` refuses a radius above 180 deg, which used to mean
the whole sky (give 180).

## The VizieR host is required (2026-12-02)

Every VizieR catalogue load names the VizieR server it asks, and there is no
default. Before, the loaders asked whatever host astroquery's own
configuration named (`vizier.cds.unistra.fr` unless `astroquery.cfg` said
otherwise); CDS answered every request with HTTP 404 on 2026-12-02, so a
default load failed. A load that does not state the host now fails before any
request, naming the setting. Add it:

- Python: the `vizier_host` keyword of `load_gleam`, `load_mals`, `load_lotss`,
  `load_vlssr`, `load_tgss`, `load_wenss`, `load_sumss`, `load_nvss`, `load_3c`,
  `load_vlass` and of `get_catalog_columns`, for example
  `load_nvss(..., vizier_host="vizier.cfa.harvard.edu")`. It is
  keyword-only and has no default, so a call without it raises `TypeError`.
  `get_catalog_info(key, live=True)` takes it for a VizieR catalogue.
- Configuration: `vizier_host` on a `gleam`, `mals` or `lotss` source;
  `options.vizier_host` on the other VizieR kinds (`nvss`, `vlass`, `wenss`,
  `mals_dr1`, `mals_dr2`, `gleam_egc`, ...); and
  `bright_catalog_kwargs.vizier_host` on a `realistic_foreground` source whose
  bright catalogue is a VizieR one, which includes the default `gleam`
  (`realistic_foreground_sky(..., bright_catalog_kwargs={"vizier_host": ...})`
  in Python). A missing one is rejected when the configuration is read.
- Command line: `radiosim simulate --sky-model gleam` needs
  `--vizier-host HOST`, and refuses it with another sky model;
  `radiosim status --vizier-host HOST` checks VizieR at that host and, without
  it, reports VizieR as not checked.

The value is a host name (`vizier.cfa.harvard.edu`, `vizier.cds.unistra.fr`,
`vizier.idia.ac.za`, ...) with no scheme or path. It need not be on
astroquery's list of mirrors. `astroquery.vizier.conf.server` and
`astroquery.cfg` no longer choose the host; an `astroquery.cfg` naming a host
outside astroquery's list still makes astroquery fail to import, so remove that
entry. For a given host the request bodies and the loaded rows are unchanged
(the 15 recorded answers, three loads each). `provenance.notes` of a VizieR
model now name the host: `vizier/nvss (host=vizier.cfa.harvard.edu)` and
`vizier/wenss (host=..., row_selection=sources)`, where they were
`vizier/nvss` and `vizier/wenss (row_selection=sources)`.

`radiosim.utils.network`: `SERVICE_ENDPOINTS["vizier"]` has no host (`None`);
`service_endpoint("vizier", host=...)`, `check_service("vizier", host=...)` and
`require_service("vizier", ..., host=...)` need the host and raise
`ValueError` without it; `check_all_services(vizier_host=...)` probes VizieR
only when given one (`NetworkStatus.vizier` is `None` otherwise). RACS (CASDA
TAP) is unchanged.

## VizieR flux limits (2026-11-26)

Every VizieR point-catalogue loader applies `flux_limit` by one rule: a row
loads exactly when its loaded flux in Jy (the catalogued value times the unit
factor, in float64) is at or above the limit. What a user sees change:

- `wenss` loads at limits that used to raise `RuntimeError` ("Unrecognisable
  token"): 2,712 of the whole-mJy limits from 1 mJy to 20 Jy (e.g. 0.043,
  0.051, 4.001 Jy), every non-whole-mJy limit (e.g. 0.0425 Jy) and a limit just
  above a row's flux. The cut is sent as an integer (`Sint>=43`).
- `mals` (DR2) can load a row whose flux equals the limit that it used to
  miss (13 of 60 sampled rows when the limit was each row's own flux).
- The cut VizieR is sent changed text on every float column: it is the limit
  in the column's unit lowered by one part in 2**21 and rounded down to 9
  decimals (`S1.4>=0.999999523` for 1 mJy, `Fpwide>=0.000999999` for 1 mJy on
  a Jy column, `>=0` for 0). Rows it returns below the limit are dropped by
  the loader, but `max_rows` can count them. Recorded loads are otherwise
  unchanged.
- A NaN or infinite `flux_limit` raises `ValueError` before any request
  (YAML already rejected it). A negative `flux_limit` from Python is a valid
  cut that also keeps negative catalogue fluxes down to it.
- An answer whose rows at or above the limit all fail the row rules raises
  even when a row below the limit passes them (it used to give an empty
  model); a row below the limit that fails the rules no longer raises when no
  row reaches the limit (it now gives an empty model and one warning).
- A load raises `RuntimeError` when VizieR serves the flux column with an
  integer type where the registry declares a float, or the reverse.

`VizierCatalogEntry` gained `flux_col_integer` (default `False`; `True` for
WENSS). A custom entry for a catalogue whose flux column VizieR serves as an
integer must set it, or its loads raise.

## WENSS point-catalogue loads (2026-11-26)

`wenss` loads change content. Before, every row of `VIII/62/wenss` loaded at
325 MHz: each multicomponent source as a whole (`flg1 = M`) and again as its
components (`C`), the polar part (`Frame` `WNP...`, observed at 352 MHz) at
325 MHz, and the band both parts cover (+74.5 to +75.8 deg) from both parts.
Now:

- The default `row_selection` is `sources` (the `S`, `M` and `E` rows). Pass
  `row_selection="components"` (YAML `options: {row_selection: components}`)
  for the `S`, `C` and `E` rows, or `row_selection="all"` for every row as
  before. On the whole table at flux limit 0 a default load has 205,999 rows
  (37,924.946 Jy) where it had 229,412 (42,849.458 Jy); in the 1 deg cone at
  (180, +50) deg it has 62 rows (10.906 Jy) where it had 73 (12.675 Jy).
- Polar rows carry `ref_freq` 352 MHz (18,186 rows); main rows keep 325 MHz.
  A model scaled to another frequency changes on those rows by
  (352/325)^(-alpha), +5.7% at alpha = -0.7. `all` also labels them 352 MHz.
- Outside `all`, a source both parts list (+74.5 to +75.8 deg) loads from the
  polar part only: the 602 main-part sources with a polar row within 60
  arcsec (638 rows) are not loaded, whole, and every other row of both parts
  is. The 1 deg cone at (0, +75.2) deg loads 59 rows (8.811 Jy) where every
  row was 81 (12.683 Jy).
- `provenance.flux_completeness_freq_hz` is 352 MHz for a load holding any
  polar row or none at all, and 325 MHz for a main-only load; the model's
  `reference_frequency` stays 325 MHz.
- `max_rows` counts rows before the main-part rows the polar part supplies are
  dropped, so a load can return fewer than `max_rows` rows.

Regenerate WENSS-based skies and visibilities. `VizierRowRule` gained
`exclude_value` with `allowed_values` (a returned value outside them raises),
and `VizierCatalogEntry` gained `survey_parts` (`VizierSurveyParts` of
`VizierSurveyPart`, each with its `superseded_rows`), with `keep_part_overlap`
on `VizierRowSelection`.

## skyh5 frames, Stokes rows, point sets and logarithmic units (2026-12-02)

These files loaded before and are now refused with a `ValueError` that names
the file:

| Input | Before | Now |
|---|---|---|
| HEALPix skyh5 file with no `Header/hpx_frame` and no `Header/frame` | ICRS, with a warning (both loaders) | refused by both loaders, naming the missing entries |
| HEALPix frame name not in lower case (`ICRS`, `Galactic`, in any of the three places a file can state it) | loaded by `skyh5_multifile`; refused by `pyradiosky_file` | refused by both, naming the frame |
| HEALPix `Data/stokes` with 1, 2 or 3 Stokes rows | loaded by `skyh5_multifile`; refused by `pyradiosky_file` | refused by both |
| `skyh5_multifile` point set whose files place a source up to about 13 arcsec apart | one source list | refused when any source moves by more than 1e-9 rad on the sky |
| FITS `BUNIT` `dex(K)`, `mag(K)`, `dB(K)`, `dex(Jy/sr)` | `dex(K)` read as 10 K per stored unit, `mag(K)` as 0.398 K, `dB(K)` as 1.26 K | refused as logarithmic or structured |

To keep using such a file, rewrite it:

```python
import h5py
import numpy as np

with h5py.File("map.skyh5", "r+") as handle:
    # A file that states no frame: write the frame the map is in.
    # A fixed-length string, as pyradiosky writes it.
    handle["Header/hpx_frame/frame"] = np.bytes_("icrs")  # or "galactic"
```

A frame written as `ICRS` or `Galactic` is replaced the same way, after
`del handle["Header/hpx_frame/frame"]` (or the text `Header/hpx_frame` or
`Header/frame` entry that holds it). A HEALPix file with fewer than four Stokes
rows needs the missing rows written as zeros, with the same `unit` attribute.
Point files of one set must be written from the same positions. A logarithmic
unit has no linear brightness to convert: convert the values to K or Jy first.
The skyh5 loaders already refused these units, and a structured unit such as
`(K, mK)` was already refused everywhere; it is now refused with the same
message.

Kelvin values of HEALPix files in `mK`, `uK`, `nK` or any other SI prefix of
kelvin, from `qK` to `QK`, change by at most one unit in the last place in both
skyh5 loaders: they are now the exact stored value times the exact prefix,
rounded once. The prefixes beyond 10^±22 (`q`, `r`, `y`, `Y`, `R`, `Q`) are
computed in integer arithmetic and load more slowly, about 0.7 µs per value.

## Sky-loader network declarations (2026-08-02)

### `LoaderDefinition.network_service` became `network_services`

A loader used to declare at most one network service, as
`network_service: str | None`. That was not expressible for a composite recipe:
`realistic_foreground` dispatches to a diffuse loader **and** a catalog loader,
reaches two services, and could therefore declare neither — so
`get_required_services()` returned nothing for the shipped
`configs/realistic_foreground_example.yaml` and the pre-flight printed
"Network: offline (no network-dependent models)" for a run that then made two
real network calls.

The field is now a tuple, and every loader that can reach the network declares
the union of what it reaches. There is no compatibility shim: the singular
spelling is gone from the package.

| Removed | Replacement |
| --- | --- |
| `LoaderDefinition.network_service: str \| None` | `LoaderDefinition.network_services: tuple[str, ...]` |
| `register_loader(..., network_service="vizier")` | `register_loader(..., network_services=("vizier",))` |
| `definition.metadata()["network_service"]` | `definition.metadata()["network_services"]`, a list |
| a loader declaring nothing | `network_services=()`, which is the default and means "purely local" |

Read the value with `get_required_services(sky_model_config)`, which returns
the set of services a configuration will actually reach. A custom loader that
imports a network client and declares no service is now a test failure, not a
silent one.

## m-mode refuses a horizon-free sum that has not converged in l (2026-12-04)

The m-mode truncation gate (predicate `sci004_two_tier_direct.v4`) gains a
tier that measures convergence in `l`: the horizon-free harmonic cube at `lmax`
and at `lcheck` against the exact horizon-free direct sum. A run passes when the
residual at `lmax` is at most `1e-8` of the largest horizon-free direct
visibility, or is at most `1e-3` of it and falls to `lcheck` by at least
`max((lcheck / lmax)**6, 5)`; otherwise `Simulator.run()` raises
`MModeTruncationGateFailed` and publishes nothing.

- **Polarized `celestial` with the celestial pole in the beam is refused**, and
  so is polarized `az_za`: both receptor bases are singular inside the beam and
  converge about as `l**-2`. On the test fixture the polarized `celestial` run
  misses the direct sum by 2.27e-2 Jy at `lmax = 16` (largest visibility 1.29
  Jy) and by 1.46e-3 Jy at 48; none of the 236 such cases measured passed. Use
  `ludwig3` or a full-efield beam for polarized m-mode work, or `rime`.
- **Unresolved smooth kernels are refused too**: a run whose horizon-free residual
  at `lmax` exceeds `1e-3` of the largest visibility no longer passes on a fast
  tail, however bright or faint the sky (both limits are relative, with no
  absolute floor). Raise `lmax` until the fringe and the beam are resolved.
- **What keeps passing**: `ludwig3`, the short dipole, unpolarized skies and
  scalar beams, in 20 cases measured.
- **The message** names `lmax`, the residual, both limits and the tail factor,
  for example "the horizon-free harmonic sum has not converged at lmax=16: it
  differs from the exact horizon-free direct sum by ... Jy ...; it falls
  slowly, ...: use receptors.frame 'ludwig3' or a full-efield beam, or
  execution.simulator='rime'". A residual that falls fast is advised to raise
  `execution.mmode.lmax` instead.
- **`result.solver.direct_gate`** gains `horizon_free_direct_cube_sha256`,
  `truncation_lmax`, `truncation_lcheck`, `horizon_free_direct_quadrature_jy`,
  `horizon_free_truncation_jy`, `horizon_free_truncation_check_jy`,
  `horizon_free_truncation_limit_jy`, `horizon_free_tail_factor`,
  `horizon_free_tail_factor_floor`, `horizon_free_tail_residual_limit_jy` and
  `horizon_free_direct_max_jy`;
  `evaluate_two_tier_gate` takes the matching inputs.
- **Expect every m-mode `scientific_sha256` to change.** The two polarized
  characterization families now name `receptors.frame: ludwig3`.
- **The `mmode_public_spectrum` message** names ordinary-polynomial spectra
  along with sampled and log-polynomial ones; the rule is unchanged.
- **Sources near or across the horizon are refused**, full-efield or scalar beam. Measured on the three-antenna test fixture (`lmax = 16`, one unpolarized 1.1 Jy source): under the short
  dipole a source that crosses the horizon (Dec -30 and +20 deg) is refused by the frame certificate's cube
  term (`cube_max` 0.626 and 0.697 Jy against 5.0e-5 Jy), which adds an error disk for every exposure piece
  holding a horizon crossing; a source within a degree of the horizon that does not cross (Dec -60 deg) is
  refused by the truncation gate's tier 2 (convergence factor 1.37 against 2.0). Dec -64 deg passes. The scalar
  aperture beam fails the same checks for the same sources, so this is not particular to full-efield beams. Use
  circumpolar sources or `rime`.

## m-mode: receptor frames, full-efield beams, Gaussians, Q/U transport and point spectra; physical Q/U rotation in both solvers (2026-12-03)

The `mmode` solver now runs every `receptors.frame`, the analytic `short_dipole`
and BeamFITS beams under `uvbeam_peak_common_v1`, aperture-physics legs and
Zernike surfaces, Gaussian sources and rows with `fixed_polarization_mask`, and
it rotates catalogue Q and U from ICRS into its frozen `CIRS(t0)` basis. What to
change:

- **Name `receptors.frame` in a polarized `mmode` document** (and in one whose
  antennas the frame would not rotate alike), as under `rime`. Without it the
  run is rejected after the sky loads (`ReceptorFrameRequiredError`); it used to
  run as `celestial`. `frame: celestial` keeps the earlier receptor model.
- **Write `harmonic_convention: radiosim.shaw-polarized-harmonics.v2`** in
  `execution.mmode`; `v1` is rejected with a message naming `v2`. The linear field `Q_H + i U_H` is now
  expanded in spin `-2` harmonics, which a smooth polarization field is
  band-limited in. The label is the package's: its `spin_ylm(s)` is the
  Goldberg et al. (1967) harmonic of spin `-s`, so this is spin `+2` in the
  usual CMB labelling. Packed polarized coefficients from `v1` are not
  interchangeable with `v2` ones.
- **Polarized `rime` results move slightly too**: both solvers now transport Q
  and U by the physical rotation of the catalogue basis (the rotation part of
  the tangent map) rather than the image of North alone (owner decision R2).
  The angle changes by 6.7e-9 rad median, 1.3e-6 rad at 10 deg from the Sun
  and 1.3e-4 rad at 1 deg; six `rime` production characterization cubes moved
  by 2.7e-10 to 4.9e-10 of their peak.
- **`result.pol_convention`** is `"sum"` on every in-memory and loaded result,
  matching the HDF5 root attribute and the `UVData` projection.
- **Expect every m-mode `scientific_sha256` to change**, and polarized results
  to change by the Q/U transport (about `2 chi` of the linear polarization,
  `chi` the ICRS-to-CIRS North angle: 1.29e-3 rad at RA 30, Dec -25 deg and
  7.7e-3 rad at RA 60, Dec -75 deg for 2025-01-01) as well as by the frame.
- **Issue codes removed**: `mmode_receptor_frame`, `mmode_short_dipole`,
  `mmode_aperture_physics`, `mmode_point_morphology` and
  `mmode_fixed_polarization` are no longer raised. `mmode_public_beam` now
  means `beams.squint` only. New: `mmode_gaussian_extent`, a Gaussian too
  extended for its orthographic tangent plane.
- **`az_za` under `mmode`** is accepted, but its frame is singular at the
  zenith, where the beam peaks, and the truncation gate refused it on the test
  fixture (horizon-free shell 4.0e-3 Jy against a 1.4e-8 Jy limit). Use `rime`
  or `ludwig3` for it.
- **Gaussian sources** are integrated on the sphere; `rime` applies the flat
  Fourier envelope at the source centre, so the two solvers differ for an
  extended source by the beam's and the `w` term's variation across it.
- **`MModeSimulator` API**: `receptor_frame_issues`, `short_dipole_issues`,
  `aperture_physics_issues` and their codes are removed;
  `static_public_capability_issues` lost its `receptors` keyword.
- **Piecewise power-law spectra, validity bounds, polarization tables and a
  nonzero rotation measure run under `mmode`** (queue row 103, stage B). The
  m-mode solver evaluates every point spectrum with the evaluator the `rime`
  solver uses, at each channel, so the two see the same Stokes values; a
  channel past a validity bound or outside a table raises `ValueError`, as
  under `rime`. `mmode_piecewise_spectrum` and `mmode_polarization_table` are
  no longer raised, and `mmode_public_spectrum` now refuses only sampled,
  log-polynomial and ordinary-polynomial spectra. Power-law results are
  unchanged bit for bit apart from the fingerprint.
- **Polarized `celestial` with a scalar beam converges slowly under `mmode`**
  when the celestial pole is inside the beam: 1.8e-2 of the largest visibility
  at `lmax = 16`, 4.6e-3 at 24, 5.7e-3 at 32, 1.1e-3 at 48 and 1.4e-3 at 64 on
  the test fixture (against an independent direct sum, horizon-free). The
  truncation gate now refuses such a run; see the entry above.

## m-mode refuses aperture-physics legs and surfaces (2026-12-02)

Lifted on 2026-12-03: see the m-mode entry above.

Under `execution.simulator: mmode`, `Simulator.run()` now raises
`UnsupportedConfigError` (`mmode_aperture_physics`, path
`beams.aperture_physics`) for a `beams.aperture_physics` block with
`blockage.support_legs` or a `zernike_surface`, before any solver computation,
and `radiosim validate` reports the same issue from the document. Such beams
ran under `mmode` before with no message, and no test checks the m-mode solver
against them. The issue's hint names the antennas that carry the block and the
refused legs and modes.

What still runs: a `blockage` with a `central_diameter_ratio` and no support
legs, which is real and axisymmetric and was measured against the closed-form
annular-pupil beam under m-mode. What to do with a refused document: run it
with `execution.simulator: rime` and its UTC-interval time grid, or remove the
legs and the surface. The refusal is a stopgap until the governed m-mode change
lifts it with a test; it is applied by `MModeSimulator.solve()` and by
`validate`, so a direct `solve_mmode()` call does not apply it. No m-mode
`scientific_sha256` changes for documents that still run.

## m-mode refuses Gaussian point sources (2026-12-02)

Lifted on 2026-12-03: see the m-mode entry above.

Under `execution.simulator: mmode`, `Simulator.run()` now raises
`UnsupportedConfigError` for a point source whose major axis is greater than
zero (`mmode_point_morphology`), before any solver computation. The m-mode
solver has no Gaussian envelope and ran such a source as a point, without a
message, so its answer for a resolved source was the point-source answer. A
shape that is neither a point nor a Gaussian (a positive minor axis with a zero
major axis, a negative axis, or a NaN or infinite axis) is refused as
`mmode_point_morphology_malformed`. A position angle on a zero-size source is
not refused, and a morphology block of zero axes runs as before.

Skies that carry sizes therefore no longer run under `mmode`. In this release
the loaders that fill the size columns are `bbs` (the `MajorAxis`,
`MinorAxis` and `Orientation` columns or their OSKAR aliases, read on every
row whatever its `Type`) and the `tgss`, `sumss`, `nvss` and `vlass`
catalogues (their major-axis, minor-axis and position-angle columns); a sky
built with a `PointMorphology` block carries them too. A run of such a sky
under `mmode` is refused when any loaded row has a major axis greater than
zero. Use `execution.simulator: rime` with its UTC-interval
time grid for such skies, or remove the sizes. The refusal is a stopgap until
the m-mode solver models Gaussian sources; it is applied by
`MModeSimulator.solve()`, so a direct `solve_mmode()` call does not apply it.
No m-mode `scientific_sha256` changes for skies without sizes.

## m-mode now rejects unused scientific inputs

The public `mmode` path accepts point-source skies with simple power-law
spectra, scalar beams, and no optional Jones terms. Inputs previously accepted
but omitted from its numerical calculation now raise `UnsupportedConfigError`
at `Simulator.run()`, after setup and before frame certification or harmonic
computation:

| Issue code | Rejected input |
| --- | --- |
| `mmode_public_jones` | Any nonempty optional chain or baseline Jones inventory |
| `mmode_public_spectrum` | Sampled per-channel Stokes spectra, log-polynomial spectra, ordinary-polynomial (BBS `LogarithmicSI=false`) spectra, or nonzero intrinsic rotation measure |
| `mmode_public_beam` | Non-scalar beams: `beams.squint` or full-efield FITS `normalization: uvbeam_peak_common_v1` |

Use `execution.simulator: rime` with its UTC-interval time grid to consume those
inputs. A successful config validation or setup does not establish m-mode
support. Simple power laws and zero RM remain supported; the existing
`mmode_public_components` rejection still refuses HEALPix-bearing and hybrid
skies.

The arithmetic for supported m-mode inputs is unchanged. Its
`scientific_sha256` nevertheless changes because the existing frame certificate
hashes the edited solver source bytes. Regenerate persisted m-mode reference
fingerprints when adopting this change.

## The simulator registry gained a second entry (2026-08-22)

### `execution.simulator` now accepts `mmode` as well as `rime`

The m-mode release registers the m-mode full-sidereal harmonic forward model.
The standing invariant is unchanged and still exact — the accepted values of
`execution.simulator` are exactly the simulator registry keys — but that set is
now `{"rime", "mmode"}`. Nothing about a direct run changes: `rime` remains the
default, its arithmetic, component order, source reduction, result bytes and
fingerprints are unchanged, and an absent `execution.mmode` block never changes
a direct run.

| Was | Now |
| --- | --- |
| `execution.simulator: Literal["rime"]` | `execution.simulator: Literal["rime", "mmode"]` |
| `ExecutionConfig` had no m-mode block | `execution.mmode`, required with `mmode` and rejected with `rime` |
| `obs_time` was one untagged UTC interval | `obs_time` is a two-shape union; the untagged interval is unchanged and remains the only `rime` input |

### `VisibilitySimulator` grew a whole-`SkyModel` boundary

Before this change the registry was not a full-sky strategy boundary:
`calculate_visibilities` accepted `SourceArrays`, so the abstract interface
described only the point component; `Simulator.run()` always called
`core.hybrid.solve_sky` itself; and `solve_sky` dispatched point sources
through the registered object while calling `calculate_visibility_healpix`
directly. Registering a second algorithm against that interface would have been
false architecture, because HEALPix and hybrid runs would still have bypassed
it.

`VisibilitySimulator.solve(request)` is the replacement boundary. It takes one
immutable `SkySolveRequest` carrying the whole resolved `SkyModel` and returns
one `SkySolveOutcome`.

| Was | Now |
| --- | --- |
| `Simulator.run()` called `core.hybrid.solve_sky(...)` directly | `Simulator.run()` calls only `get_simulator(name).solve(request)` |
| a strategy implemented `calculate_visibilities(SourceArrays, ...)` only | a strategy implements `solve(SkySolveRequest)`; `RIMESimulator` still implements both, and its `solve` is a thin wrapper around the same `solve_sky` path |
| `HybridSolveOutcome.component_names` was read by the API | `SkySolveOutcome.components` |

`calculate_visibilities` is not removed: it is still the point-component kernel
`solve_sky` dispatches through, and `RIMESimulator` still implements it
unchanged. `MModeSimulator` deliberately does not: it raises rather than
quietly delegating a point-only call to a direct kernel.

### `RIMESimulator.supports_polarization` is a class attribute, not a property

Capability truth is class-local and pins two facts in one
assertion: `MModeSimulator.supports_polarization is False` beside the unchanged
`RIMESimulator.supports_polarization is True`. Reading both from the classes
themselves is what makes the pair checkable, so the flag is now a plain class
attribute on both. Instance access is unaffected.
`RIMESimulator.supports_gpu` remains a property. It was `False` at that point and
is `True` since one NVIDIA GPU was measured; `MModeSimulator.supports_gpu` is
`False`.

### `SimulationResult.solver` is a tagged union

A direct run still carries the unchanged `SolverResultProvenance`, with the same
six fields and byte-identical serialization. An m-mode run carries
`MModeSolverResultProvenance` instead. Readers reconstruct and authenticate
whichever arm was written; a reader that silently relabels an m-mode record as
`rime` is a failure rather than a fallback.

### HEALPix sky coefficients under `mmode` are the pixel measure

The m-mode sky path reads a HEALPix payload as the **pixel measure**
`a_lm = sum_pix(s_pix * Omega_pix * conj(Y_lm(n_pix)))` over canonical-RING
pixel centres — the same measure the private direct oracle sums. A continuous
band-limited reinterpretation of the map, a ring-weighted quadrature, or any
iterated transform is a different sky object and is rejected. This affects only
the `mmode` path; the direct solvers' HEALPix handling is unchanged.

Registering the strategy makes no fingerprint, speed or accelerator claim.

## The m-mode solver became full Stokes (2026-08-24)

### `MModeSimulator.supports_polarization` is now `True`

Capability truth for this solver is class-local, and the full-Stokes release is
what changes it. `MModeSimulator.supports_polarization` is now `True`,
declared on the class itself, beside the unchanged
`RIMESimulator.supports_polarization is True`. Both values are still stated
together in one characterization assertion, which is what makes the pair
checkable.

`MModeSimulator.supports_gpu` is unchanged and remains `False`. A polarized
capability is not a speed claim: no end-to-end accelerator run of this solver
has been measured.

| Was | Now |
| --- | --- |
| `MModeSimulator.supports_polarization is False` | `MModeSimulator.supports_polarization is True` |
| a sky with non-zero `Q`, `U` or `V` was rejected | a full-Stokes sky is integrated |
| every m-mode snapshot carried `execution_path: "scalar"` | `execution_path` is `"scalar"` or `"polarized"`, from the resolved payload |
| `tangent_polarization_frame` was always the literal `not_applicable_scalar_m1` | a linearly polarized run carries the six-key `TangentPolarizationFrame` block |

### A polarized m-mode sky must declare its tangent-polarization frame

`stokes_q` and `stokes_u` are components in a tangent basis, not self-describing
numbers, so a polarized m-mode source now requires the six-key
`tangent_polarization_frame` block described in
[the sky-model guide](user_guide/sky_models.rst). A source that declares linear
polarization without it is rejected during config resolution with the
`mmode_polarization_frame` issue code, before backend allocation, output-path
creation or any harmonic work. An `I`/`V`-only payload may omit the block,
because `V` is a scalar with no tangent-basis dependence.

### The resolved receptor matrix now enters the m-mode kernel

The m-mode kernel is the same reference-phase response the direct RIME builds,
and it now composes each antenna's resolved `M_p = H_p C_p` into the sampled
beam response before forming the coherency, using the same
`radiosim.core.jones.receptor` code objects the direct chain uses.

**Stokes-`I` results are unchanged by this.** For a unitary receptor
`M P^I M^H = (1/2) M M^H = (1/2) I2`, so the factor cancels exactly; every
scalar result, digest and gate value is preserved bit for bit.
It is load-bearing for polarized components only, where omitting it would report
the wrong correlation for any array that is not the default unrotated linear
one.

Two conventions are worth stating explicitly because they are easy to conflate:

- The RadioSim-to-Shaw basis bridge is `D = diag(-1, 1)`; the kernel uses
  `D P^X D` and the sky uses the matching `U_H = -U`. `D` is **not** the
  east-X permutation and does not replace it — that permutation is antidiagonal
  and stays inside the antenna Jones matrix. There is no additional fitted or
  configurable `V` flip.
- The constant chain terms act in the **celestial** tangent basis of each
  direction, which is the basis the spin expansions use. Every mount-dependent
  tangent rotation belongs to the `P` term, which is exactly the identity for
  the shipped `fixed` and unspecified mounts. A ground-anchored,
  direction-dependent response would need a measured tangent transport; that is
  not in this scope.

### Nothing about a direct run changes

`rime` remains the default. Its arithmetic, component order, source reduction,
result bytes and fingerprints are unchanged.
The m-mode work adds no fingerprint, speed or accelerator claim.


## Typed polarization materialization evidence

`radiosim.core.sky.containers` exposes `PolarizationOperation`,
`PolarizationMaterialization` and `PolarizationMaterializationEvidence`.
The private canonical native identity factory now returns the named evidence
object in place of `_NativeIdentityReceipt`. Its new `brightness_conversion`
field holds the exact enclosing `BrightnessConversion` enum. Consumers verify
that context against the actual owner; a plain string is not an enum substitute.

The twelve scientific record fields, four operation fields and serialized
preimages are unchanged. The context is an additional evidence field, not a
new serialized record field. The former private class names have no aliases.
Constructing a record or evidence object does not prove a conversion occurred;
the actual-value consumer still validates it. This type extraction does not
attach evidence to `HealpixData`, normalize a loader output or enable new
m-mode inputs.


### Native component materialization attachment groundwork

`HealpixData` can carry `tangent_polarization_frame` and
`polarization_materialization` as typed, jointly validated component fields.
Their defaults remain null: existing raw loader models acquire no canonical
convention claim. Frame-only attachment and mapping-to-evidence coercion are
refused. A retained identity is recomputed against actual stored values after
constructor normalization, and `SkyModel` joins its final conversion context.

On attached owners, `replace()` verifies the old evidence before rebuilding and
preserves that exact evidence object. It refuses dropping/reissuing evidence or
changing bound values, frame, grid, channel metadata or storage precision.
Actual unchanged replacements preserve the complete record and sidecars.
Until separately implemented child operations exist, transformations that alter
an attached payload refuse at this boundary. Unbound transformations retain their
existing behavior. The explicit canonical-only completion helper remains private
and binds resolved stored values; earlier constructor conversion history is not
claimed. This groundwork does not normalize loader output, propagate records
through every public operation or admit native public m-mode simulations.

For every attached-owner construction, completion, validation or replacement,
the caller must exclude mutation/rebinding through all payload, frequency-axis
and pixel-ID aliases for the entire interval: old-record validation,
normalization, all scans/hashes and publication. Frozen fields, read-only flags
and `model.replace()` may share storage; they establish neither exclusive
ownership nor a coherent concurrent snapshot. Later sequential stale-alias
checks are separate and do not prove safety against concurrent writers.


### Native evidence at sky preparation

`prepare_sky_model` revalidates attached native evidence against the actual input
model and preserves it on unchanged single-model returns, including hybrid
returns with an existing point payload. Until child-materialization operations
exist, it refuses combining attached inputs or converting an attached map to
points before that work. `allow_lossy` and disjointness options do not authorize
dropping evidence. Existing grid checks remain enforced. Raw unbound models
retain their preparation behavior and acquire no inferred convention claim.
The caller must exclude writes/rebinding through all payload/axis/ID aliases
for the entire preparation call; shared read-only arrays are not a snapshot.
This wrapper guard does not cover independent lower-level operation calls or
change native m-mode admission. Single-model passthrough still uses the actual
model context; this change does not reinterpret existing option overrides.


### Attached native export boundary

`to_pyradiosky` and `save_skyh5` validate a selected attached HEALPix owner
against its actual model brightness context, then export through the P1-to-E
materialization chain. `to_pyradiosky` returns the wrapped theta/phi
`pyradiosky.SkyModel` (U sign flipped, frequencies sorted). `save_skyh5`
writes a staged native skyh5 file with the
`radiosim_polarization_materialization` transfer attribute, then stashes
`radiosim_provenance`. `load_skyh5` restores identity-attached stored-native
HealpixData from that attribute, including original frequency order and IAU U.
This applies also to I-only attachments only when the native chain accepts
them; the accepted chain is Rayleigh-Jeans, all-Stokes, ICRS RING, float64.
`clobber=True` does not overwrite an existing native destination. Loader
kwargs and non-float64 HEALPix precision are refused on native load.

Raw null/null native owners retain their existing export behavior; this is
compatibility, not polarization-convention qualification. An explicitly selected
point component of a hybrid retains its existing export path and makes no claim
to preserve the unselected native component. Missing hybrid selection still
requires an explicit representation. Exclude mutation or rebinding through all
payload, frequency-axis and pixel-ID aliases for the whole export/save call;
read-only flags and shared backing are not exclusive ownership. This is local
public attached save/load wiring, not a claim of native interoperability.


## Direct-RIME catalogue polarization transport

Point and HEALPix direct-RIME runs now transport catalogue Q/U into the
solver's operational apparent North/East basis per source and time, before
applying the Jones chain. Supply Stokes in the catalogue's declared native
tangent basis; remove any external correction previously applied for the
omitted ICRS transport. I/V and unpolarized simulations retain their physics.
Polarized visibility values and fingerprints change. This does not change the
separate frozen-CIRS m-mode frame model.

The six affected legacy polarized raw-cube pins are retained only under an
explicit zero-transport ablation to protect the rest of the kernel. They are
not fingerprints of corrected production output. Independent spherical-oracle
tests cover the new transport; no old platform digest is relabelled as a
measurement of the new physical model.

Corrected-production fingerprints now accompany those legacy ablations for all
six polarized workloads: polarized HEALPix, heterogeneous receptors, full
E-field beams, Gaussian morphology, two-time point polarization, and squint
with rotated linear receptors. The production test runs the unpatched solver
and records its cube under a distinct diagnostic name, so reference cubes and
failure reports cannot be confused with the zero-transport model.

All six platform/Python cells now have measured production pins, each reproduced
in two fresh processes using the unchanged lockfile. The ARM observations use
the native `osx-arm64-py311` and `osx-arm64-py312` environments. The additional
observations use `osx-64-py311` and `osx-64-py312` binaries under Rosetta on
macOS 27.2, and `linux-64-py311` and `linux-64-py312` binaries in an Ubuntu 24.04
x86-64 container under Docker Desktop translation (glibc 2.39). Both translated
venues run on an Apple M1 Max and report Nehalem BLAS dispatch. These are
observations of those runtime classes, not measurements on native Intel CPUs.

The source snapshot for the new x86 observations is `a609780`. Imports were
checked against the isolated source tree. Additional legacy Nehalem digests
were admitted only after the actual pre-transport solvers from `4e35b38`
reproduced the zero-transport ablations byte-for-byte in the same environment.
All historical legacy digests remain in their observation sets.

An unobserved runtime class still fails explicitly with the existing
fingerprint diagnostics. Measure and adjudicate that class independently;
never copy a legacy or another environment's digest into a production cell.

Native Linux x86-64 observations were subsequently measured from source snapshot
`63133f3` on a physical AMD Ryzen 9 5900X, with no virtualization detected, in
both locked Python environments. Imported source paths and source/lockfile
hashes were checked, and every workload reproduced in two fresh processes.
Six additional production digests were appended for the heterogeneous-receptor,
full E-field, and squint workloads; the other three workloads in each environment
reproduced existing production digests. Every historical production pin remains.
All six legacy ablations in each environment reproduced the pre-transport solvers
and matched existing legacy pins, so the legacy table needed no changes.

Corrected-production native Intel macOS measurements remain pending. The recorded
`osx-64` production observations still describe Rosetta, and must not be presented
as native Intel CPU measurements.

## Point and HEALPix conversion keep polarization, sign and spectrum

Measured sizes are in the changelog.

- `materialize_healpix_model()`, `point_sources_to_healpix_maps()` and
  `prepare_sky_model(representation="healpix_map")` carry each point source's
  Q/U to the centre of its pixel by parallel transport. Regenerate polarized
  maps made from point sources, and remove any correction you applied yourself.
- `materialize_point_sources_model(lossy=True)`, and
  `visibility.allow_lossy_point_materialization`, keep zero and negative
  Stokes-I pixels with their Q/U/V. For the old selection of positive pixels,
  mask the result: `sky.replace(point=sky.point.masked(sky.point.flux > 0))`.
  A map with NaN, infinite or `healpy.UNSEEN` pixels is refused: leave
  unobserved pixels out with `HealpixData.hpx_inds`, or set them to 0.
- The converted sources carry `point.spectrum`, the map's values at its own
  channels, and no fitted `spectral_index`. Code that evaluated them at other
  frequencies must put the map on those channels first
  (`resample_sky_frequencies`). `execution.simulator: mmode` refuses them
  (`mmode_public_spectrum`); use `rime`.
- In the mapping `healpix_map_to_point_arrays()` returns, `per_channel_flux`,
  `per_channel_stokes_*` and `channel_frequencies` are filled when
  `healpix_maps` is given, which now requires `observation_frequencies`.
- `clear_other` is gone from both `materialize_*` functions. Drop
  `clear_other=True`. Where `clear_other=False` was used to look at both forms,
  keep the input model beside the returned one. Do not put both in one model
  to simulate: a hybrid sky is their sum.

## Planck HEALPix regridding preserves physical intensity

`regrid_healpix_model()` now changes NSIDE for Planck-labelled Stokes I in
physical intensity space, then converts back using the model's brightness
convention. Each frequency channel is treated separately. When expressed as
per-pixel Jy, the calculation uses the input pixel area before regridding and
the output pixel area when converting back; the total integrated intensity
is conserved within the configured storage precision.

Previously the function averaged stored temperatures directly, even for
`brightness_conversion="planck"`. The Planck law is nonlinear, so this changed
the physical intensity of nonuniform maps. For example, at 2 GHz a parent
pixel with four children at `[0.02, 0.04, 0.08, 0.16]` K was assigned `0.075` K.
Preserving the children's average intensity instead gives about
`0.080845946` K; the old result was about 12.24% low in integrated intensity.

Regenerate Planck maps downsampled by earlier versions from their original
inputs, and regenerate visibilities computed from those maps. The discarded
intensity cannot be recovered from an old averaged temperature alone.
Planck pixels converted during regridding must be finite and strictly
positive, and the existing conversion-domain checks remain in force.

Rayleigh-Jeans maps retain the existing direct temperature-regridding path,
including signed and zero pixels. The frequency grid, coordinate frame,
RING/NEST ordering, storage precision and native-evidence protections are
unchanged; regridding cannot drop or reissue an attached native identity.
This correction affects Stokes I only. Q/U/V retain their existing
component-wise spatial resampling; spin-aware transport between pixel
directions is a separate design decision.

## ICRS point-to-Galactic HEALPix polarization now uses the Galactic basis

Raw `point_sources_to_healpix_maps()` with `coordinate_frame="galactic"` and
point contributions to unattached Galactic HEALPix combination now rotate
each source's ICRS Q/U into the Galactic tangent basis before pixel binning.
Previously the source positions changed frame while Q/U were accumulated
unchanged. Public `materialize_healpix_model()` still targets ICRS maps.

The source Stokes values are evaluated at each output frequency first,
including sampled-channel selection or spectral scaling and Faraday rotation.
Each source's Q/U is then rotated in Jy, before accumulation, brightness
conversion and storage casts. This also applies when the reference Q/U are
zero but sampled channels carry linear polarization. I and V are unchanged
by the basis rotation. Linear-polarization amplitude is preserved for each
source; summed amplitudes can change when colliding contributions cancel.

Regenerate affected Galactic maps and polarized simulations, and remove any
external compensation for the previously missing rotation. Inputs remain
IAU North-through-East; no additional HEALPix/COSMO U-sign flip is applied.
Brightness-domain checks continue to apply to the rotated, binned fluxes.

The transport from a source direction to its assigned pixel centre came later;
see "Point and HEALPix conversion keep polarization, sign and spectrum".
Pixel-position quantization remains lossy, so an
exact polarization round-trip requires pixel-centred sources. The public
preparation guard still rejects linearly polarized ICRS points binned into
Galactic maps carrying attached native evidence; this change does not drop
or reissue that evidence.

## Galactic HEALPix-to-point polarization now uses the ICRS basis

Raw `healpix_map_to_point_arrays()` and lossy point materialization now rotate
Galactic Q/U into the ICRS tangent basis of their returned RA/Dec. Previously
only positions changed frame, leaving Q/U in the Galactic basis. The input
Stokes convention remains IAU North-through-East; this rotation does not
perform a separate HEALPix/COSMO U-sign correction.

At each retained pixel, with `p` the ICRS position angle of Galactic North,
the conversion applies `(Q + i U)_ICRS = (Q + i U)_Galactic * exp(2 i p)`.
Native brightness components are converted to Jy first, then rotated in full
precision before the configured storage cast. An absent Q or U map supplies
zero; a single populated component can therefore produce both output columns.
I, V, linear-polarization amplitude, selected pixels/channels and ICRS inputs
retain their behavior.

Regenerate point catalogs and polarized simulations made from affected raw
Galactic maps, and remove any external compensation previously applied for
this missing rotation. The `lossy=True` requirement and restrictions on
dropping attached native evidence remain in force.

## Gaussian sources cannot be rasterized into HEALPix

`materialize_healpix_model()` and HEALPix-targeted preparation/combination now
raise `ValueError` when a contributing point payload has a nonzero Gaussian
major or minor width. They previously put the source's integrated flux into a
single pixel and silently dropped its widths and position angle. The rejection
also covers one-axis and subpixel Gaussians. Both widths must be exactly zero
for a morphology-bearing component to be treated as a delta source.

Enabling `visibility.allow_lossy_point_rasterization` does not authorize this unsupported
conversion. That opt-in applies only to point-position quantization.

Use the direct RIME solver with `visibility.sky_representation: point_sources`,
or use `hybrid` to sum Gaussian point components and diffuse HEALPix emission
without converting between them. Programmatic `prepare_sky_model()` with no
explicit representation preserves this hybrid structure for mixed inputs.
Previously materialized Gaussian maps need to be regenerated through an
appropriate representation; their discarded morphology cannot be recovered
from the pixel maps.

## Source-centred direct-RIME Gaussian morphology

Gaussian envelopes now use each source's transported tangent-plane baseline
coordinates, rather than the array's horizontal east/north components. The
vertical baseline component participates, and catalogue position angles and
angular scales are transported through the same apparent coordinate mapping
as the source position. This changes resolved-source visibility amplitudes,
including unpolarized Stokes I. Point components and zero-baseline integrated
flux retain their behavior.

The model is a local Gaussian Fourier approximation: source curvature and
variation of the Jones response across its extent are not integrated. The
regression reference resolves narrow Gaussian brightness distributions into
point samples and checks quadrature convergence separately from model error.

Only the Gaussian production fingerprint family changes. Old transported-Q/U
fingerprints remain in an explicitly named horizontal-projection ablation.
The older zero-polarization-transport Gaussian pin additionally disables the
new morphology projection. Neither historical ablation describes corrected
production output; their original observations remain intact.

## UVFITS and Measurement Set visibility convention

RadioSim keeps one internal visibility convention, used in memory
(`SimulationResult.visibilities`), in HDF5, and in the summary JSON:

```text
V_pq = sum_s J_p B_s J_q^H exp(-2*pi*i*(u*l + v*m + w*(n - 1)))
(u, v, w) = (x_q - x_p) / lambda   in local ENU
(l, m, n) = ENU direction cosines of the apparent source direction
```

That is a fixed-zenith reference with an `exp(+i*omega*t)` time convention and
the coherency `B = (1/2)[[I+Q, U+iV], [U-iV, I-Q]]`.

UVFITS and Measurement Set files follow pyuvdata's convention instead. pyuvdata
defines `V_12 = <V_1^* V_2>` with `uvw = x_2 - x_1`, where RadioSim's cube is
`<V_1 V_2^*>`. In RadioSim's own `J` and `B`, unprojected data are therefore

```text
V_12 = sum_s conj(J_1 B_s J_2^H) exp(+2*pi*i*(u*l + v*m + w*n))
```

with the Jones matrices and the coherency conjugated. Earlier versions of this
section, and the `visibility_convention=` `HISTORY` line of files written before
this change, left the conjugate out. `J_1 B J_2^H exp(+2*pi*i*...)` is right only
if its `J` and `B` already mean the conjugates of RadioSim's. matvis sums the conjugated form,
`conj(A_1) A_2^T` for an unpolarized sky with the stored beam samples `A`.
pyuvsim has the same fringe but sums `A_1 conj(B) A_2^H`, so it agrees only where
the beam phases cancel or the file holds `exp(-i*omega*t)` phasors (see "Time
convention of complex BeamFITS samples" in `docs/user_guide/beam_models.rst`).
The stored visibilities were right and have not changed: the writer stores, per
baseline and channel centre frequency, for all four correlations:

```text
V_file = conj(V_radiosim) * exp(+2*pi*i * b_up * nu / c)
```

and pyuvdata then phases those data to the ICRS zenith of the first time
sample. Moving the conjugate from one antenna's voltage to the other's
conjugates each correlation in place, so the
correlation labels are not swapped and the physical sign of Stokes V is
preserved: the conjugate of RadioSim's coherency is pyradiosky's
`(1/2)[[I+Q, U-iV], [U+iV, I-Q]]`. Autocorrelations have `b_up = 0`, so they
are only conjugated. The conversion and pyuvdata's phasing both run in
`complex128` for MS and UVFITS alike, and a cube the file stores as `complex64`
(every MS, and the UVFITS file of a `complex64` result) is rounded once, after
phasing.

Earlier exports stored the internal cube unconverted. Those files were
phase-conjugated: a source at the declared phase centre showed twice its
in-memory fringe phase instead of zero, images were point-reflected through the
phase centre, and non-coplanar baselines carried an extra `exp(-2*pi*i*w)`
(1.26 rad for 3 m of height at 120 MHz). Regenerate any UVFITS or MS written by
an earlier build. The projection identity in the `RADIOSIM_PROJECTION_JSON=`
record moves from `astropy-zenith-icrs+pyuvdata-phase_to_time.v1` to
`radiosim-conj-times-exp-plus-2pi-i-w-to-pyuvdata-unprojected+astropy-zenith-icrs+pyuvdata-phase_to_time.v2`,
and RadioSim's readers reject the `.v1` identity. `HISTORY` gains one line:

```text
visibility_convention=pyuvdata-phased:V_12=sum_s(conj(J_1 B J_2^H))*exp(+2j*pi*(x2-x1).(s-s0)/lambda);from_radiosim=conj(V_radiosim)*exp(+2j*pi*w_up*nu/c)-then-phase_to_time
```

To compare a file with an in-memory result, read the file with pyuvdata, call
`UVData.unproject_phase()`, and compare with
`conj(result.visibilities) * exp(+2j*pi*b_up*nu/c)`. HDF5 and summary JSON are
unchanged.

## Franzen 2019 confusion counts

The `franzen2019_gleam_154mhz` dN/dS preset now uses the published quadratic
coefficient `a2 = -0.388`; it previously used `+0.388`. This preset is the
default `dn_ds` of `poisson_confusion` and of the `realistic_foreground`
confusion layer (`confusion_dn_ds`), so any sky drawn from it changes even with
an unchanged `seed`: the Poisson mean, the number of sources, and the flux of
every source differ.

The old curve was U-shaped and agreed with the corrected one only at exactly
1 Jy. Expected counts per steradian, old versus corrected:

| Band at 154 MHz | Old | Corrected |
|-----------------|-----|-----------|
| 0.1-1 Jy | 7.5e4 | 2.7e4 |
| 10 mJy-1 Jy | 3.9e7 | 1.6e5 |
| 1 mJy-3.3 Jy | 2.0e12 | 1.1e6 |
| 30-75 Jy (full sky, sources) | about 7200 | about 52 |

Regenerate any confusion layer, and any visibilities computed from one, that an
earlier build produced with this preset. The other presets
(`gervasi2008_150mhz`, `intema2017_tgss_150mhz`, `mandal2021_lotss_150mhz`) are
unchanged.

## Brightness units in HEALPix file loaders

`fits_image`, `pyradiosky_file` (HEALPix files) and `skyh5_multifile`
(HEALPix files) now parse the declared brightness unit with `astropy.units`
through `radiosim.core.sky.support.brightness.parse_brightness_unit`. SI
prefixes are honoured exactly, so a map in a prefixed unit now loads at its
physical brightness instead of being off by the prefix:

| Declared unit | Loader | Old result | Now |
|---------------|--------|------------|-----|
| `mK`, `uK` | all three | 1e3x, 1e6x too bright | exact |
| `mJy/beam`, `uJy/beam` | `fits_image` | 1e3x, 1e6x too bright | exact |
| `mJy/pixel` | `fits_image` | 1e3x too bright | exact |
| `MJy/sr` | all three | 1e6x too faint (FITS, pyradiosky) / read as K (skyh5) | exact |
| `mJy/sr` | all three | 1e3x too bright (FITS, pyradiosky) / read as K (skyh5) | exact |

Unprefixed `K`, `Jy/sr`, `Jy/beam` and `Jy/pixel` inputs load exactly as
before, and the `brightness_conversion` label each loader attaches is
unchanged.

### A FITS image must declare `BUNIT`

A FITS image with no `BUNIT`, an empty `BUNIT`, or a `BUNIT` that is not a
temperature or Jy-per-area unit now raises `ValueError`; it was previously read
as kelvin. Add the keyword before loading, for example:

```python
from astropy.io import fits

with fits.open("map.fits", mode="update") as hdul:
    hdul[0].header["BUNIT"] = "K"  # or "mK", "Jy/beam", "MJy/sr", ...
```

Accepted spellings include `K`, `mK`, `uK`, `K_RJ`, `K (RJ)`, `Jy/sr`,
`mJy/sr`, `MJy/sr`, `Jy/beam`, `JY/BEAM`, `mJy/beam`, `uJy/beam`, `Jy/pixel`
and `JY/PIXEL`; any unit `astropy.units` parses and that converts to one of
`K`, `Jy/sr`, `Jy/beam` or `Jy/pixel` without an equivalency is accepted.
All-uppercase *prefixed* spellings such as `MJY/SR` or `MK` are rejected
because an uppercased prefix cannot distinguish milli from mega; write the
prefix in its SI case. `K_CMB` (thermodynamic temperature) and a bare `Jy` are
rejected rather than read as Rayleigh-Jeans kelvin.

### skyh5 HEALPix files must declare a brightness unit

A `skyh5_multifile` HEALPix file whose `Data/stokes` `unit` attribute is
missing, empty, or not a temperature or `Jy/sr`-equivalent unit is rejected
before any data is read. Files written by pyradiosky always carry the unit, so
only hand-written files are affected.

## BBS `LogarithmicSI` and ordinary-polynomial spectra

`load_bbs` (YAML `kind: bbs`) now honours the `LogarithmicSI` column of
BBS / makesourcedb / DP3 / WSClean sky models. It is read per row, then from
the format-line default (`LogarithmicSI='false'`), then defaults to `true`,
as in DP3. A value is read by its first character in either case (`t`, `y`,
`1` true; `f`, `n`, `0` false), as DP3 and OSKAR read it; any other first
character raises `ValueError`, as in DP3, including a blank inside quotes
(`' t'`, which was read as true).

| `LogarithmicSI` | Meaning of `SpectralIndex = [c0, c1, ...]` | Before | Now |
|-----------------|---------------------------------------------|--------|-----|
| absent or `true` | `log10 S = log10 I + sum_k c_k (log10(nu/nu0))**(k+1)` | same | unchanged |
| `false` (WSClean default) | `S = I + sum_k c_k (nu/nu0 - 1)**(k+1)` (Jy) | read as log10 polynomial | evaluated exactly |

A WSClean component list written with the default `LogarithmicSI=false` now
predicts different visibilities at every channel away from the reference
frequency; regenerate any visibilities simulated from one. Other changes on
`LogarithmicSI=false` rows:

- Negative and zero Stokes I components are kept (they were dropped), and the
  flux at a channel may be negative where the polynomial crosses zero; it is
  never clipped. A positive `flux_limit` still removes negative components,
  because it compares reference-frequency Stokes I.
- An empty `SpectralIndex` (`[]`) is a flat spectrum, on logarithmic rows too
  (see "BBS files: stated conventions" below).
- Q/U/V without a `RotationMeasure` field follow `polarization_spectrum`:
  `follows_stokes_i` scales them by `S(nu)/I`, keeping fractional polarization
  constant, and `fixed` keeps them in Jy as DP3 does. A source with zero
  reference Stokes I cannot carry Q/U/V that follow Stokes I and is rejected.
- `point.spectral_index` holds only the display slope `c0 / I`; the spectrum is
  `point.spectral_coeffs` on the rows `point.ordinary_polynomial_mask` selects.
- `execution.simulator: mmode`, `materialize_healpix_model`, HEALPix
  combination, catalog-guided `subtract_bright_sources` and `to_pyradiosky` /
  `save_skyh5` raise instead of approximating the spectrum. Use
  `execution.simulator: rime` with a point-source representation.

`write_bbs` writes `LogarithmicSI=false` on ordinary-polynomial rows, and a
source's own `ReferenceFrequency` when it differs from the header, so a
`write_bbs` / `load_bbs` round trip reproduces both spectral forms exactly.
Programmatic models can carry ordinary polynomials through
`create_from_arrays(..., spectral_coeffs=..., ordinary_polynomial_mask=...)`;
the mask needs `spectral_coeffs` with at least two columns (pad with zeros).

## Declared tangent-polarization frames are applied

`sky_model.sources[].tangent_polarization_frame` used to be validated and
recorded but never applied. `Simulator` setup now applies it to each source's
loader output, before combination and before either solver:

| Declaration on a source | Before | Now |
| --- | --- | --- |
| `position_angle: north_through_west` | ignored; `U` read as IAU | `U` negated to IAU north-through-east (point `stokes_u`, `spectrum.stokes_u`, HEALPix `u_maps`) |
| `coordinate_frame: galactic` on a point source | ignored | `ValueError`: point Q/U are in the ICRS basis of their RA/Dec |
| `coordinate_frame` differing from a HEALPix map's own frame | ignored | `ValueError`: RadioSim does not relabel a tangent basis |
| canonical declaration on a linearly polarized HEALPix map | ignored | the map carries the canonical frame (stored-native identity) |

A document that declared `north_through_west` now produces different polarized
visibilities and a different `scientific_sha256`; one that declared the
canonical `icrs` / `north_through_east` block, or no block, is unchanged
(except that a declared polarized HEALPix map now carries the attached frame).
If a catalogue's Q/U are in a Galactic tangent basis, rotate them to the ICRS
basis yourself and declare `icrs`. Rotation measure is a physical quantity and
is never altered by the declaration.

A HEALPix payload carrying the attached frame combines with other sky sources
(see "HEALPix combination honours each map's brightness label" below) as long
as every polarized contribution is canonical in one coordinate frame; the
combined payload carries the canonical frame.

## PySM3 polarization angles change sign of U

`load_pysm3` (`kind: pysm3`) with `include_polarization: true` now converts
PySM3's HEALPix/COSMO Q/U (position angle North through West,
`U_COSMO = -U_IAU`) to RadioSim's IAU convention after the Galactic-to-ICRS
spin-2 rotation, and attaches the canonical ICRS tangent frame. Every PySM3
Stokes `U` value changes sign relative to earlier releases, so every polarized
PySM3 visibility changes; regenerate any polarized PySM3 simulation. Stokes
`I`, scalar PySM3 runs (`include_polarization: false`) and the `Q` map are
unchanged.

| PySM3 polarization | Before | Now |
| --- | --- | --- |
| loaded `u_maps` | `+U` of the rotated COSMO field | `-U` of the rotated COSMO field (IAU) |
| `healpix.tangent_polarization_frame` | `None` | canonical ICRS frame |
| `tangent_polarization_frame` declared on the source | ignored | only the canonical ICRS block is accepted; `north_through_west` is rejected (it would flip `U` twice) |
| combined with another source (`sky_model.sources`, `realistic_foreground`) | combined | refused by `prepare_sky_model` until combination carries native materialization evidence |

Remove any external `U -> -U` correction previously applied to PySM3 output.

## Rayleigh-Jeans is the default brightness convention; Planck rejects T <= 0

The default Stokes-I `brightness_conversion` changes from `planck` to
`rayleigh-jeans` everywhere a default exists: `SkyModel`, the YAML
`sky_model.brightness_conversion`, the `fits_image`, `pyradiosky_file`,
`skyh5_multifile`, `bbs`, VizieR/RACS, `test_sources` and `poisson_confusion`
loaders, the `create_*` factories, `combine_healpix`, and the `method`
argument of `brightness_temp_to_flux_density` /
`flux_density_to_brightness_temp`. Radio sky maps in kelvin are
Rayleigh-Jeans brightness temperatures, `T_RJ = c^2 I / (2 k nu^2)`, and the
conversion is linear, so negative pixels of a mean-subtracted map now survive.

| Situation | Before | Now |
| --- | --- | --- |
| HEALPix map with no declared convention | Planck: `T <= 0` pixels zeroed, cold pixels suppressed (5 mK at 120 MHz gave 0.53 of RJ) | Rayleigh-Jeans: exact `2 k T nu^2 / c^2`, negatives kept |
| explicit `planck`, any Stokes-I pixel `T <= 0` or non-finite | silently zeroed (solver, combination, HEALPix-to-point) | `ValueError` naming the count |
| explicit `planck`, negative intensity read back to kelvin | zeroed | `ValueError`; an exactly empty 0 Jy pixel stays 0 K |
| `subtract_bright_sources`, negative pixels | clipped to ~0 K (RJ), or the channel silently switched to RJ (Planck) | kept unchanged (RJ); `ValueError` if the result leaves the Planck domain (Planck) |
| unknown conversion name | treated as Planck | `ValueError` |

Every HEALPix visibility of a map that did not declare a convention changes;
regenerate them. To keep the old arithmetic for a map that really holds
thermodynamic temperatures, set the convention explicitly:

```yaml
sky_model:
  brightness_conversion: planck
```

or pass `brightness_conversion="planck"` to the loader. Such a map must then be
strictly positive and finite in every pixel, so a partial-sky FITS
reprojection (blank pixels are 0 K) or a rasterized point catalog cannot be
simulated under Planck; use `rayleigh-jeans` for them. Remove any
`brightness_conversion: rayleigh-jeans` lines you added only to override the
old default; they are now redundant.

## HEALPix combination honours each map's brightness label

`prepare_sky_model` / `combine_healpix` used to read *every* HEALPix input
through the target `brightness_conversion`, so a Rayleigh-Jeans map combined
under `brightness_conversion: planck` (or a Planck map under
`rayleigh-jeans`) was reinterpreted in the other convention. Any second source
triggered it, including a point catalogue in a `hybrid` run, so an RJ map
(every polarized skyh5 / `pyradiosky_file` map and polarized `pysm3` is
always RJ) under a global `planck` label lost `x / (e^x - 1)` of its
intensity (17% for a 20 mK map at 150 MHz) and `V_hybrid != V_point + V_healpix`.

Each input is now read in its own label, intensities are summed, and the sum is
converted once into the target label:

| Situation | Before | Now |
| --- | --- | --- |
| RJ map + any source under a `planck` target | RJ kelvins read as Planck | intensity preserved, stored as the Planck temperature of that intensity |
| Planck map + any source under a `rayleigh-jeans` target | Planck kelvins added as RJ | converted through the Planck law |
| all inputs and target `rayleigh-jeans` | exact kelvin sum | unchanged (bit-identical) |
| `planck` input with a `T <= 0` / non-finite pixel, `rayleigh-jeans` target | passed through | `ValueError` |
| negative summed intensity (e.g. a mean-subtracted RJ map) under a `planck` target | `ValueError` only if read as Planck | `ValueError` |
| unknown target name | treated as Planck | `ValueError` |
| declared `monopole_k` when labels differ | summed across labels | dropped; the measured full-sky monopole stands in |

A single input is still returned unchanged with its own label. The output
model's `brightness_conversion` is the target, and its values are correct in
that label. Polarized Q/U/V maps are K_RJ under either label, as before.

Combining a canonically framed polarized HEALPix map (polarized `pysm3`, or a
source with a declared `tangent_polarization_frame`) with other sources is no
longer refused: the combined HEALPix payload carries a fresh canonical
stored-native identity. `prepare_sky_model` still refuses, with a message
naming the reason, HEALPix inputs in different coordinate frames, linearly
polarized point sources binned into a Galactic framed map, and a
`point_sources` result that would convert the framed map.

## Full-efield beams rotate the sky basis into the beam frame

A `normalization: uvbeam_peak_common_v1` beam used to compose
`E = C^dagger J_native`, applying the file's beam-frame matrix directly to the
celestial `(North, East)` coherency. The per-direction rotation between the two
bases was assumed to come from `P`, but `P` is the identity for the `fixed` and
unspecified mounts that every layout-file and known-telescope instrument
resolves to, so linearly polarized sources were coupled into the wrong feeds
away from the meridian (a `Q = 1` source ten degrees East of the zenith landed
in `XX` instead of `YY`), and a `beams.pointing` offset left the beam's
polarization basis behind when it rotated the pattern. `E` is now
`C^dagger J_native R(psi(s))`, where `psi` is the position angle of the beam
frame's own zenith seen from the direction: the parallactic angle without a
pointing offset, and the angle to the tilted boresight with one.

What changes:

- **Polarized results with full-efield beams change.** Visibilities, result
  fingerprints and `scientific_sha256` move for any run with nonzero `Q` or `U`
  through a `uvbeam_peak_common_v1` beam. The response to an unpolarized or
  purely circular (`Q = U = 0`) source is unchanged up to rounding (a real
  rotation commutes with those parts of the coherency); a linearly polarized
  source changes in every correlation, `XX + YY` included, because a
  non-unitary efield Jones leaks `Q`/`U` into the parallel hands. Scalar
  `peak` beams, analytic beams and squint are untouched.
- **A full-efield beam requires a fixed or unspecified antenna mount.** An
  antenna that resolves to `alt-az`, either Nasmyth hand, or `equatorial` and
  is assigned a full-efield beam is rejected during setup with the new
  `radiosim.core.beam.FullEfieldMountError` (a `BeamAssignmentError`). A
  rotating mount needs `jones.P`, which would apply the field rotation a second
  time; an equatorial mount contradicts the file's declared fixed mount. The
  previous workaround — a pyuvdata dataset declaring alt-az mounts plus
  `jones.P` — is no longer accepted; use an instrument whose antennas are
  `fixed` or carry no mount metadata.
- **`load_beam_system` takes `site_latitude_rad`.** It is keyword-only,
  defaults to `None`, and is required (a `TypeError` otherwise) whenever any
  antenna is assigned a full-efield definition. `Simulator` passes the resolved
  instrument's latitude.
- **The recorded factorization literal changed** from
  `receptor_conjugated_native_efield_v1` to
  `receptor_conjugated_celestial_native_efield_v2`, in `BeamFileProvenance`
  and the handler scientific fingerprint.
- **Characterization.** The full-efield workload's six transported production
  pins are retained unchanged as an explicit zero-rotation ablation
  (`psi(s) = 0`); the corrected production cube is pinned separately and has
  so far been measured only on `osx-arm64-py311` and `osx-arm64-py312`. Its
  other platform cells fail closed until measured.

## Polarization leakage uses the CASA D form, and `kind: ixr` leaks

`jones.D` used `D = [[1, d0], [-d1^*, 1]]`, and `kind: ixr` gave both feeds the
same `d`. That matrix is `sqrt(1 + |d|^2)` times an SU(2) rotation: its
singular values are equal, so its intrinsic cross-polarization ratio
(Carozzi & Woan 2011, from the singular values) was infinite whatever `ixr_db`
said, and an unpolarized source acquired no cross-hand power at all.

What changes:

- **The matrix is now `D = [[1, d0], [d1, 1]]`**, the Conway & Kronberg /
  Thompson, Moran & Swenson (2017, Chapter 4) form that a CASA `Dgen`, `Dfgen`
  or `DfLLS` table stores. Under `jones.value_convention: casa_disk` such a
  table's `(c0, c1)` is written as `d0: c0`, `d1: c1` with no sign or
  conjugate when `D` is used alone or with `G`; see "Typed complex Jones values
  need `jones.value_convention`" above for the other cases. (An earlier version
  of this entry also promised AIPS and MIRIAD solutions; that was never
  measured and is withdrawn.) An unpolarized source gives
  `XY = c (d_p0 + d_q1^*)` and `YX = c (d_p1 + d_q0^*)`.
- **An `explicit` or `frequency_polynomial` block written for the old form**
  reproduces its old matrix if every `d1` (or `coefficients1` entry) is
  replaced by `-conj(d1)`; `d0` is unchanged.
- **`kind: ixr` now builds the Hermitian `D = [[1, d], [d^*, 1]]`**
  (`d0 = |d| e^{i phi}`, `d1 = d0^*`), whose singular values `1 +- |d|` give a
  realized IXR of exactly `1/|d|^2 = 10^(ixr_db/10)`. At 20 dB an unpolarized
  source now shows `|XY / XX| = 2 sqrt(IXR) / (1 + IXR) = 0.198`. The old
  output, an array-wide `(Q, U)` rotation, is what `explicit` with
  `d1 = -conj(d0)` produces, if that is what was wanted.
- **`phase_rad` of an `ixr` block** is the phase of feed 0's `d`; feed 1
  carries its negative. It no longer means "the same phase on both feeds",
  and it does not change the realized IXR.
- **An antenna whose two feeds do not share one `ixr` specification is
  rejected during setup** with an `InvalidJonesConfigError`: a
  single-feed `ixr` override, an `ixr` override on an `explicit` array, an
  `ixr` array with one feed overridden explicitly, or two `ixr` feeds with
  different `ixr_db` or `phase_rad`. The IXR is a property of the antenna's
  whole matrix; override both feeds with the same `ixr` block, or write the
  per-feed values with `kind: explicit`.
- **`leakage_from_ixr_db` returns only feed 0's value**;
  `radiosim.core.jones.polarization_leakage.leakage_pair_from_ixr_db` returns
  the `(d0, d1)` pair.
- **Every visibility and fingerprint of a run with `jones.D` changes.**

## The ionospheric dispersive phase is a phase advance

`jones.Z` applied `exp(-2 pi i k_TEC sTEC / nu)`, the sign RadioSim gives a
*delay*. The ionosphere's refractive index is below one, so it advances the
carrier phase (excess phase path `-40.308 TEC / nu^2`) and delays only the
group; the factor is now `exp(+2 pi i k_TEC sTEC / nu)`, with
`k_TEC = 40.308e16 / c` unchanged.

What changes:

- **Visibilities of any run with a nonzero electron column change.** Each
  antenna's dispersive phase is conjugated, so a `gradient` screen's baseline
  phase changes sign, and a source seen through a TEC gradient is now
  displaced *toward* higher TEC by `40.308 grad(TEC) / nu^2` radians (it used to
  move the same distance the other way). A `constant` screen still cancels
  exactly on every baseline.
- **`IonosphereJones.dispersive_phase_rad`** returns `+2 pi k_TEC sTEC / nu`,
  positive for a positive column.
- **The Faraday-rotation half is unchanged**: `F(RM lambda^2)` still raises
  the IAU position angle by `RM lambda^2` for `RM > 0`.

## A TEC gradient names where it is evaluated, and the TEC constant is CODATA's

- **`jones.Z.tec` with `kind: gradient` requires `evaluated_at`.** The previous
  code added each antenna's ground offset to the reference ray's ground arc, so
  the column differed between antennas as under `evaluated_at: antenna`. That
  value reproduces the old visibilities of a run without other changes, up to
  the new constant. `pierce_point_shell` and `pierce_point_ground_projected` use
  each antenna's own pierce point, on the shell or projected to the ground.
- **`k_TEC` is `e^2 / (8 pi^2 eps_0 m_e) 1e16 / c = 1344536590.70` Hz per TECU**
  from CODATA 2022, not `40.308e16 / c = 1344530154.92`: every dispersive phase
  grows by 4.79e-6 of itself, and the fingerprints of every run with a nonzero
  electron column can change.
- `ResolvedTecModel` takes `evaluated_at`, required with a gradient, and
  `pierce_point_offset_m` takes `antenna_position_enu_m`.

## Tapered circular apertures are the exact transforms of their illumination

The `gaussian`, `parabolic`, `parabolic_squared` and `cosine` tapers of
`circular_aperture`, and the derived taper profile of
`analytical_illumination`, were far-field approximations that did not
correspond to the illumination they documented. The default beam, a 10 dB
Gaussian, was about 7% too narrow (solid angle 0.886 of the true value), and
the error grew with the taper: at 20 dB the beam was narrower than a
uniformly illuminated dish.

What changes:

- **Every taper is the exact Hankel transform of a stated aperture
  illumination `f(rho)`, `rho = 2r/D`**, normalized to one on boresight, and
  `edge_taper_db` (`T`) is the *realized* voltage edge `f(1)/f(0) =
  10^(-T/20)`:

  | `kind` | `f(rho)` | HPBW (`lambda/D`) |
  |---|---|---|
  | `uniform` | `1` | 1.029 |
  | `gaussian` | `exp(-alpha rho^2)`, `alpha = T ln10 / 20` | 1.149 / 1.297 / 1.464 at 10 / 20 / 30 dB |
  | `parabolic` | `C + (1 - C)(1 - rho^2)`, `C = 10^(-T/20)` | 1.137 at 10 dB |
  | `parabolic_squared` | `C + (1 - C)(1 - rho^2)^2` | 1.166 at 10 dB |
  | `cosine` | `cos(pi rho / 2)` (fixed; zero edge) | 1.297 |

  The Gaussian is a pure truncated Gaussian, not a pedestal; a 10 dB request
  previously produced the pattern of no single illumination. The pedestal
  tapers previously realized 14.5 dB (`parabolic`) and 17.5 dB
  (`parabolic_squared`) for a 10 dB request. The cosine taper previously
  evaluated the one-dimensional line-source pattern `cos(pi u/2)/(1 - u^2)`;
  it still takes no `edge_taper_db`.
- **`analytical_illumination` uses its derived edge taper as the realized
  edge** of the chosen profile, the same meaning as an authored
  `edge_taper_db`. The derivation itself (the illumination voltage at the
  reflector edge angle) is unchanged.
- **`aperture_physics` pupils use the same realized-edge pedestal**,
  normalized to unit mean, under the convention literal
  `radiosim.circular_stage1_pupil_profiles.v2` (was `v1`), so blockage and
  Zernike runs on a `parabolic` or `parabolic_squared` pupil change too.
- **The functions in `radiosim.core.jones.beam.analytic`**
  (`gaussian_taper_pattern`, `parabolic_taper`, `parabolic_squared_taper`,
  `cosine_taper`) return the same exact patterns; they delegate to the
  runtime evaluator.
- **A Gaussian `edge_taper_db` above about 600 dB is rejected** with
  `BeamSamplingDerivationError` when the beam loads, because its exact
  expansion would need more lambda-function orders than the evaluator
  supports.
- **Every visibility and fingerprint of a run with one of these beams
  changes**, including the default configuration. The handler scientific
  fingerprint of a tapered beam now carries the
  `radiosim.circular_taper_exact_hankel.v1` convention; uniform, rectangular,
  elliptical, numerical-illumination and BeamFITS handlers keep their
  identities. There is no option to restore the old patterns.

Characterization: the tier-6/7 workload and shipped-configuration digests that
used a tapered beam are re-pinned from unpatched solvers on `osx-arm64-py311`
and `osx-arm64-py312` (other platform cells fail closed until measured); their
earlier six-cell digests are retained as an explicit pre-exact-taper ablation
that restores the old far-field formulas. The m-mode family observation sets
are re-measured on `osx-arm64-py311`.

## The `rime` solver uses one pinned, offline IERS table

The direct-sum solvers used whatever Earth-orientation (UT1-UTC and polar
motion) table astropy found or downloaded. They now use the packaged
`astropy_iers_data/data/finals2000A.all`, the table the m-mode solver already
used, and never download. See the user guide page *Earth orientation (IERS)
and offline execution*.

What changes:

- **No download, whatever your astropy configuration.** During a solve,
  RadioSim sets `astropy.utils.iers.conf.auto_download = False`,
  `iers_degraded_accuracy = "error"` and the pinned `earth_orientation_table`,
  and restores your values afterwards. A table you install in your own
  session (`earth_orientation_table.set(...)`) no longer affects a run. The
  observability planner, UVFITS / Measurement Set export and reading, and the
  metadata read of a dataset-backed instrument behave the same way (the
  instrument read tolerates dataset times outside the table, because the LSTs
  pyuvdata derives there are discarded).
- **Dates outside the installed table are rejected.** A `rime` observation
  with a sample centre after the table's last predicted day (or before 1973)
  fails during configuration resolution with `ConfigSemanticError`, issue code
  `iers_range` on `obs_time.start_time`. Previously it downloaded a newer
  table or crashed inside the solve. To simulate later dates, update the
  table (`pixi update astropy-iers-data`, or `pip install -U
  astropy-iers-data`). Programmatic calls that bypass resolution raise
  `radiosim.core.iers.IersCoverageError` (a `ValueError`, `code ==
  "iers_range"`).
- **The `rime` solver record has two new required fields**:
  `iers_table_sha256` (part of `scientific_sha256`) and
  `iers_package_version` (bound by `provenance_sha256`, not by
  `scientific_sha256`). Code that builds `SolverResultProvenance` directly must
  pass both:

  ```python
  from radiosim.core.iers import installed_iers

  SolverResultProvenance(
      solver="rime",
      sky_representation="point_sources",
      convention="radiosim.rime-zenith-drift.v1",
      execution_path="polarized",
      components=("point",),
      component_element_counts=(3,),
      iers_table_sha256=installed_iers().table_sha256,
      iers_package_version=installed_iers().package_version,
  )
  ```

  HDF5 files and summaries written before this change have a `rime` solver
  record without these fields and are rejected on read; re-run to regenerate
  them.
- **Fingerprints and some numbers change.** Every `rime` `scientific_sha256`
  changes because the record names the table. Visibilities change where the
  ambient table differed from the packaged one: under astropy 8.0.1 (the
  `py312` environment) astropy's default table substitutes IERS-B polar
  motion, so every cube there moves slightly; under astropy 7.1.0 the cubes of
  the shipped configurations and characterization workloads are unchanged.
- **`SkySolveOutcome` gains `iers_table_sha256` and `iers_package_version`**,
  which a `rime` strategy must set; the API copies them into the result.

## Saved results verify against the version that wrote them

`provenance_sha256` binds the RadioSim version a result was built under. The
HDF5 reader used to recompute it with the version installed *at read time*, so
any upgrade (or downgrade) made every saved result unreadable with
`UnsafeResultInputError`. It now recomputes the digest from the producer
version the file records in its `radiosim_version` root attribute.

What changes:

- **Format and producer are separate.** The HDF5 `schema_version` (`4.0.0`) is
  the only compatibility key: any release that reads `4.0.0` reads every
  `4.0.0` file. `radiosim_version` is producer metadata, verified through
  `provenance_sha256`; editing it still fails verification. A newer
  `schema_version` is rejected with `UnsupportedSchemaVersionError`, whose
  message now says the file came from a newer RadioSim and names the upgrade
  remedy. The HDF5 layout and schema version are unchanged.
- **`SimulationResult.radiosim_version` and
  `LoadedSimulationResult.radiosim_version`** are new attributes. A live
  result records the installed version when it is built; a loaded result
  reports the version that wrote the file. The HDF5 writer stores the result's
  value instead of re-reading the installed version at save time, and the
  UVFITS / Measurement Set `radiosim_version=` HISTORY line does the same.
- **`ResultProducerVersionWarning`** (in `radiosim.io.result_errors`, a
  `UserWarning`) is emitted by `load_result_hdf5` when the producer differs
  from the installed release. The load still succeeds. Silence it with
  `warnings.filterwarnings("ignore", category=ResultProducerVersionWarning)`.
- **`build_loaded_simulation_result` requires `radiosim_version=`**, the
  producer version the stored record names. Code that calls it directly must
  pass the stored value (not `importlib.metadata.version("pyradiosim")`).
- **Summary JSON `1.3.0`** adds `result.radiosim_version`, so the summary
  records the version its `provenance_sha256` binds. Additive, hence a minor
  bump; every `1.2.0` key keeps its path and meaning.

No fingerprint changes: the digest recipe is the same, so a result built and
read under one release has the same `provenance_sha256` as before.

## Region-limited extragalactic draws keep their expected count

`extragalactic_point_sources` with a `region` now draws
`λ = counts_per_sr × region.area_sr()` sources in expectation in every mode.
Before, the clustered point form (the default, `clustering_amp > 0`) and the
streamed `representation="healpix_map"` form used the Poisson rate only on
pixels whose centre lies inside the region, so they lost 4-100% of the sources
(all of them for a cone smaller than a pixel at the chosen `nside`).

What changes:

- **Seeded region-limited realizations change.** A clustered point draw or a
  `healpix_map` draw with a `region` and an unchanged `seed` yields a different
  realization: counts are now drawn on every pixel that intersects the region,
  and the HEALPix form now draws one dither per source of each chunk (to
  reject sources outside the region) before that chunk's fluxes and spectral
  indices. Expect about `1 / (old ratio)` more sources and proportionally more
  total flux; the old ratio was 0 for a 0.3 deg cone, 0.43 for 0.6 deg,
  0.84-0.88 for 1-2 deg, 0.96 for 5 deg and 0.78 for a 2x2 deg box at
  `nside=64`. Regenerate any such sky, and any visibilities computed from one.
- **A region-limited `healpix_map` covers the intersecting pixels.** Its
  `hpx_inds` are now `region.healpix_cover(nside)`, which can include boundary
  pixels whose centre lies outside the region (each holds only in-region
  flux). Averaging the map over its pixels therefore understates the region's
  mean temperature; integrate it instead
  (`maps.sum() * pixel_area / region.area_sr()`). Applying
  `SkyModel.filter_region(region)` to it drops those boundary pixels.
- **New `SkyRegion.healpix_cover`.** An abstract method on `SkyRegion`,
  implemented by `ConeRegion`, `BoxRegion` and `UnionRegion`; a custom
  `SkyRegion` subclass must implement it. `healpix_mask` is unchanged.

Unchanged: the isotropic point form (`clustering_amp=0`, `point_sources`),
which was already correct, and every draw without a region, which is
bit-identical.

## `UnionRegion.area_sr()` is exact and takes no `nside`

`UnionRegion.area_sr()` now returns the exact solid angle of the union instead
of counting centre-inside HEALPix pixels at `nside=512`. For unions of
sub-degree members the old value was off by a few percent (2.6% low for two
disjoint 0.3 deg cones), and that value was the expected source count of
region-limited synthetic draws.

What changes:

- **The `nside` keyword is gone.** Call `union.area_sr()`; passing `nside=`
  raises `TypeError`. The result no longer depends on any resolution. If you
  relied on the pixel count itself, compute it explicitly:
  `region.healpix_mask(nside).sum() * healpy.nside2pixarea(nside)`.
- **Seeded union draws change.** `poisson_confusion` and the isotropic
  `extragalactic_point_sources` point form (`clustering_amp=0`) with a union
  `region` and an unchanged `seed` draw `N ~ Poisson(λ)` with the corrected
  `λ = counts_per_sr × area`, so they yield a different count and a different
  realization (for two overlapping 0.5 deg cones at RA 150 and 150.6 deg,
  Dec -25 deg, the `poisson_confusion` `λ` for 1-100 mJy moves from 435.7 to
  432.3). Every union draw, including the clustered point and `healpix_map`
  forms, records the corrected `λ` in its provenance notes; their positions,
  fluxes and maps are unchanged, since their per-pixel rates never used `λ`.
  Regenerate any union-limited sky that should reflect the corrected count.
- **Union members must be cones, boxes or unions of them.** A union holding a
  custom `SkyRegion` subclass raises `TypeError` from `area_sr()`; before, it
  counted that member's `healpix_mask` pixels.
- **`ConeRegion.area_sr()` saturates at the whole sphere.** A radius above
  180 deg returns `4π` (it returned `2π (1 - cos r)`).

Unchanged: every draw with a cone, a box or no region is bit-identical, as
is `UnionRegion.contains`, `healpix_mask` and `healpix_cover`.

## The Niell hydrostatic mapping function peaks in winter

`jones.T` with `mapping_function: niell` (then the default) computed each
hydrostatic coefficient as `xi_avg + xi_amp cos(2 pi (doy - 28) / 365.25)`.
That is Niell's eq. (5) as printed in JGR (1996, p. 3234), but the printed
plus sign is a recognised misprint: RTKLIB's `tropmapf()` notes that the
paper "has bugs in eq.(4) and (5)", Foelsche & Kirchengast (2002) eq. 10 prints
the corrected minus sign with day 28 as the winter extremum, Niell's own Fig. 2
shows the hydrostatic function largest in winter, and every independent
implementation subtracts (RTKLIB `nmf()`, Orekit `NiellMappingFunctionModel`,
GPSTk). The coefficients are now `xi_avg - xi_amp cos(...)`. The old sign was a
half-year shift: each latitude got its summer mapping function in winter.

What changes:

- **`niell_mapping_function(component="hydrostatic")`,
  `TroposphereJones.mapping_factors` and `TroposphereJones.delay_s`** change at
  every latitude poleward of 15 deg, by up to 0.0124 at 10 deg elevation,
  0.0669 at 5 deg and 0.1741 at 3 deg (largest at `|latitude| >= 75` deg). At
  45 deg N on day 28 the slant hydrostatic delay at 5 deg grows by 106 mm on a
  2.307 m zenith delay. The wet function and every site within 15 deg of the
  equator are unchanged.
- **Visibilities change only where the antennas' zenith hydrostatic delays
  differ**, that is `zenith_delay.kind: saastamoinen` with antennas at
  different heights. A baseline's phase moves by
  `2 pi nu (ZHD_p - ZHD_q) dm / c`: about 0.65 mm of zenith-delay difference
  per km of height difference times the change in the mapping function, at
  most 3.5e-4 rad per km at 150 MHz and 3.3e-3 rad per km at 1.4 GHz at 3 deg
  elevation. Re-run such simulations if that matters to you. With an
  `explicit` zenith delay, or on a flat array, results are unchanged up to
  rounding.

## BBS files: rejected rows, and what `write_bbs` writes

`load_bbs` (YAML `kind: bbs`) rejects rows that DP3, OSKAR and WSClean read
differently, with the file and line in the message:

| Row | Before | Now |
| --- | --- | --- |
| Empty Stokes I field | dropped; kept at 0 Jy with `LogarithmicSI=false` | needs `empty_field_convention`: `dp3` reads 1 Jy, `oskar` 0 Jy (OSKAR and WSClean) |
| No Stokes I column, or a row that ends before it | dropped; kept at 0 Jy with `LogarithmicSI=false` | needs `empty_field_convention`: `dp3` reads 1 Jy; `oskar` refuses it, as OSKAR does |
| `GAUSSIAN` with an empty or missing `MajorAxis` or `MinorAxis` | axis 0 | needs `empty_field_convention`: `dp3` reads 1 arcsec, `oskar` 0 |
| `GAUSSIAN` with unequal axes and an empty or missing `Orientation` | 0 deg | needs `empty_field_convention`: `dp3` reads 1 deg, `oskar` 0 |
| No format line, first row neither numeric nor DP3's default layout | raw `ValueError`, or dropped where Stokes I was missing | `ValueError` naming both layouts |

A format line with a fixed value, `Type=fixed'POINT'`, now takes no field of the
rows (DP3's rule) under `empty_field_convention: dp3`, which such a file needs;
under `oskar` the column takes a field and the fixed value is not used, as OSKAR
reads it. A file that carries a field for such a column anyway, because
the old reader needed one, must drop that field. `# (...)=format` without a
space is a format line; it used to be a comment, and a numeric file that has one
is now read in the columns it names.

`write_bbs` writes different files:

- Positions are in degrees (`123.4deg`), not sexagesimal. DP3 and OSKAR read
  both; WSClean reads sexagesimal positions only, so a file for WSClean needs
  them converted.
- `Q`, `U`, `V` appear when any of them is present or any source has a rotation
  measure; `OrientationIsAbsolute='true'` appears before `Orientation` with
  Gaussian sources (WSClean does not know that column); every spectral term is
  written.
- `ReferenceFrequency` has a format-line value only when the model has a
  reference frequency or `reference_frequency_hz` is given. There is no 100 MHz
  fallback: a source without a reference frequency is refused unless
  `reference_frequency_hz` is given.
- A model the format cannot hold is refused before the file is opened. To write
  one whose metadata is the problem, remove it:
  `sky.replace(point=dataclasses.replace(sky.point, metadata=None))`.

A file that the old `write_bbs` wrote from a model with a rotation measure and
Q = U = 0 everywhere has no `Q` and `U` columns and cannot be loaded; add them
with zeros, or write the model again.

## BBS files: stated conventions, position columns and reader rows

`load_bbs` (YAML `kind: bbs`) asks which reading a file means where DP3 and
OSKAR read it differently. Each option has no default; it is required only when
the file has what it concerns, refused when the file has none, and recorded in
`sky.provenance.reader_conventions`.

| File content | Before | Now |
| --- | --- | --- |
| `Ra` or `Dec` as a bare number (`10.5`), format line | degrees | needs `plain_angle_unit: rad` or `deg` (OSKAR reads radians) |
| `Ra` or `Dec` as a bare number, DP3's default layout | `ValueError` | needs `plain_angle_unit` |
| Empty or missing Stokes I, or Gaussian axis or orientation | `ValueError` | needs `empty_field_convention: dp3` or `oskar` (table above) |
| Q, U or V with a spectral slope and no `RotationMeasure` field | Q, U, V scaled with Stokes I | needs `polarization_spectrum: follows_stokes_i` (the old reading, OSKAR's) or `fixed` (DP3's) |
| Logarithmic row with an empty or missing `SpectralIndex` and a reference frequency | power law -0.7 | flat; write `SpectralIndex='[-0.7]'` for the old spectrum |
| `RaD`/`DecD`, `ra_deg`/`dec_deg`, `RaH`/`RaM`/`RaS`, `DecH`/`DecD`/`DecM`/`DecS` columns | ignored; the position was 0 | read, in degrees or as DP3's parts |
| A format with `Ra` and `RaD` (or any second right ascension or declination), or with none | the second column ignored; a missing one read as 0 | `ValueError` at the format line, as OSKAR refuses it (DP3 too, except `RaD` with `ra_deg`, a name DP3 does not read) |
| A quoted value (`'1.5'`, `'GAUSSIAN'`) or a comma inside quotes | `ValueError`, a split row, or (`'GAUSSIAN'` without axes) a point that escaped the empty-shape refusal | the value without its quotes |
| An empty column name (`Name, , Ra`) | dropped, shifting later fields | a column whose field is not read |
| `I=1.5` in the format line, without quotes | column named `I=1.5`, default lost | default `1.5`, as OSKAR reads it |
| A format line separated by blanks (`# (Ra Dec I)=format`) | a comment (numeric layout, degrees) | a format line; its bare numbers need `plain_angle_unit` |
| OSKAR numeric row of 11 numbers | `RotationMeasure` and axes read one column early, angle lost | OSKAR's older row: axes and angle, no rotation measure |
| OSKAR numeric row of 10 numbers | read as a 12-column row | `ValueError`; OSKAR skips the line and reads the rest of the file |
| OSKAR numeric row with a field starting with `#` (`10 20 2 # note`) | `ValueError` | the row ends at that field, as OSKAR reads it |
| OSKAR numeric row of more than 12 fields | the first 12 read, no message | the first 12 read, as OSKAR reads them, with a warning |
| A position that is not finite (`nandeg`) | NaN, or dropped by a region | `ValueError` naming the line |
| `LogarithmicSI` that is not a whole word (`tru`, `fals`, `nope`, `10`) | `ValueError` | read by its first character, as DP3 and OSKAR read it; a first character that is neither true (`t`, `y`, `1`) nor false (`f`, `n`, `0`) is still refused, as DP3 refuses it (OSKAR reads it as true) |

A model with `fixed_polarization_mask` (from `polarization_spectrum: fixed`)
runs under `execution.simulator: rime` only; `mmode`,
`materialize_healpix_model`, HEALPix combination, catalog-guided
`subtract_bright_sources` and `to_pyradiosky` refuse it. `write_bbs` writes a
fixed row with an empty `RotationMeasure` field where the file has that
column; load the file with `polarization_spectrum: fixed`.

## Diffuse loaders take a required `output_frame`

pygdsm and PySM3 maps are written on Galactic HEALPix pixels. Every diffuse
source now chooses the frame of the map it loads; there is no default.

- Python: `load_diffuse_sky(..., output_frame="icrs")`,
  `load_pysm3(..., output_frame="galactic")`. Without it the loaders raise
  `TypeError`.
- Configuration: `output_frame:` on `kind: diffuse_sky` and `kind: pysm3`,
  in `options:` of a diffuse alias (`gsm2008`, `gsm2016`, `lfsm`, `haslam`),
  and in `diffuse_kwargs:` of `kind: realistic_foreground`.
- CLI: `radiosim simulate --sky-model gsm --output-frame icrs`.

`output_frame: icrs` is the closest to the old behaviour, but its values
change: the map is rotated at `working_nside` (the model's native NSIDE by
default) before it is averaged down, where earlier releases averaged down
first, and the rotation is astropy's true ICRS instead of healpy's FK5 (J2000)
frame. `output_frame: galactic` keeps the Galactic pixels and only averages;
it is the route with no interpolation error. Combine a Galactic map with ICRS
maps through `radiosim.core.sky.convert_healpix_frame`, or load every diffuse
source in one frame: a document that mixes frames is rejected. The PySM3
polarized load's Stokes I now equals the unpolarized load's. The provenance
note of a diffuse load ends with its frame and working NSIDE.

## Catalogue load conventions

Every VizieR and RACS catalogue load, every catalogue source in a
configuration, and the `realistic_foreground` bright catalogue now state the
conventions that change what they load. None has a default; a load that leaves
one out is refused before any request, naming the choices.

| Field | Where | Former behaviour | State to keep it (where possible) |
|---|---|---|---|
| `flux_limit` | every catalogue | 1.0 Jy, or the registry's `default_flux_limit` | the value used before |
| `flux_quantity` | every catalogue | peak for GLEAM (`Fpwide`), VLSSr and RACS; integrated elsewhere | `peak` or `integrated` accordingly |
| `table` | RACS | Low read sources, Mid and High components, from tables CASDA no longer serves | `sources` or `components` |
| `row_selection` | WENSS, VLASS, MALS | `sources`, `main_sample`, DR1 `spw2`, DR2 `real` | the selection name (VLASS also offers `main_with_sidelobes`) |
| `source_sizes` | TGSS, SUMSS, NVSS, VLASS | fitted columns loaded as intrinsic sizes | `intrinsic` keeps SUMSS and VLASS; no value keeps TGSS (beam-including axes) or NVSS (upper limits as sizes) |
| `size_upper_limits` | NVSS under `intrinsic` | limits loaded as sizes, blank angle as 0 deg | `zero`, `half` or `limit` |
| `resolved_test` (+ `resolved_error_multiple`) | TGSS under `intrinsic` | none | `flux_ratio`, or `size_errors` with a multiple |
| `spectral_index` (+ `fixed_spectral_index` or `missing_spectral_index`) | every catalogue | GLEAM index or -0.8, MALS index or 0.0, -0.7 elsewhere, RACS 0 | `catalogue` with the former missing value, or `fixed` with -0.7 (RACS 0) |
| `flagged_pointings` | MALS DR1 | flagged pointings loaded | `include` |
| `bright_catalog_flux_min_jy` | `realistic_foreground` | 3.3 Jy | `3.3` |

Two behaviours change without a field to restore them:

- MALS DR1 repeat groups skip a pointing more than `winner_noise_ratio` times
  noisier than the group's quietest (3 unless written). A very large ratio
  gives the nearest-centre winner back.
- A Gaussian row with unequal axes and a blank position angle is refused, and a
  row whose minor axis exceeds its major one loads with the axes swapped and
  the angle turned by 90 deg.

Registry and API renames: `VizierCatalogEntry.major_col`, `minor_col` and
`pa_col` are `sizes` (`CatalogSizes`); `spindex_col` and `default_spindex` are
`spectral_index` (`CatalogSpectralIndex`, no default); `flux_col`, `flux_unit`
and `flux_col_integer` are `fluxes` by quantity; `default_flux_limit` and
`default_row_selection` are removed. `get_point_catalog_metadata` returns
`spectral_index_col` and `spectral_index_error_col` instead of `spindex_col` and
`default_spindex`. `radiosim simulate --sky-model gleam` is refused; use a YAML
document.

## `fits_image` takes a stated route, frame and polarization reference

A `fits_image` source now states how it is loaded; nothing is assumed.

- `representation:` is required: `healpix_map` (the old behaviour) or
  `point_sources` (one source per nonzero image pixel at its exact ICRS
  position, nothing resampled). Python: `load_fits_image(path,
  representation=..., ...)`.
- On `healpix_map`, `nside:` (the old default was 128) and `resampling:` are
  required. `resampling: interpolate` is the old bilinear sample at each
  HEALPix pixel centre; `flux_conserving` deposits each image pixel's flux on
  the HEALPix pixels with bilinear weights, conserving the total. `nside`,
  `resampling`, `resolution_limit` and `output_frame` are refused on
  `point_sources`.
- The HEALPix route refuses an image whose resolution (`BMIN`, or the pixel
  scale without a beam) is below `resolution_limit` HEALPix pixel widths: 24
  for `interpolate` and 36 for `flux_conserving` unless the source sets
  another value. Both were measured over the whole sphere, the HEALPix poles
  included; the poles set the `interpolate` value. A file that loaded before
  may now be refused; the error names the NSIDE that passes, the memory it
  takes, and the point-source route. Lower `resolution_limit` only knowing the
  visibility error that buys: the user guide ("FITS images") tables it by
  ratio, and an image away from the polar caps of the output frame measured
  far smaller errors with `interpolate`.
- `output_frame:` (`icrs`, `galactic`, `native`) is required for an image that
  is not ICRS. `output_frame: icrs` is the old pixel grid; a polarized
  non-ICRS image's Q/U are now rotated into the ICRS basis (they were stored
  unrotated).
- `polarization_reference:` (`frame_north` or `image_vertical`) is required for
  an image with nonzero Stokes Q or U, and refused otherwise. `frame_north` is
  the old reading.
- A `Jy/beam` image needs `beam_convolved: true`, and the statement is refused
  for any other unit.
- `Jy/pixel` images are divided by each pixel's own solid angle instead of the
  reference pixel's: wide-field values change by `1/cos(theta) - 1` on SIN
  (6.4% at 20 degrees from the centre, 15% at 30).
- A `north_through_west` `tangent_polarization_frame` on a `fits_image` source
  is applied by the loader before the Q/U rotation; the result carries the
  canonical frame.

## Off-grid frequencies are refused; resampling is explicit

Owner decision D10. A sampled spectrum or cube is read only at its own
samples, found by one rule: a requested frequency matches a sample at most
`sky_model.frequency_match_tolerance_hz` away (absolute, 1 Hz unless set).

- A point per-channel table, a HEALPix cube (in the solver, in a hybrid
  combine, in point-to-HEALPix binning and in the sky plots), a FITS cube and
  `materialize_point_sources_model(frequency=...)` no longer take the nearest
  channel: a frequency between samples or outside them raises
  `OffGridFrequencyError` (a `ValueError`). The run grid must be among the
  samples, or the source must declare a resampling:

  ```yaml
  sky_model:
    frequency_match_tolerance_hz: 1.0   # optional; 0 asks for equality
    sources:
      - kind: fits_image
        filename: cube.fits
        representation: healpix_map
        nside: 128
        resampling: interpolate
        frequency_resampling: loglog     # cubic, loglog or nearest; no default
        frequency_extrapolation: false   # true lets the rule leave the band
  ```

  `frequency_resampling` is accepted on `pyradiosky_file`, `skyh5_multifile`
  and `fits_image`. In Python use
  `radiosim.core.sky.resample_sky_frequencies(sky, frequencies, rule=...)`.
  `nearest` reproduces the old lookup (ties to the lower sample), now stated
  and recorded in `provenance.reader_conventions`.
- `HealpixData.resolve_frequency_index`, `get_map_at_frequency` and
  `get_stokes_maps_at_frequency` raise for an off-grid frequency.
  `nearest_channel_index` and `nearest_channel_index_with_warning` are
  removed, with the per-lookup warning.
- `materialize_point_sources_model` labels the points with the matched
  channel's own frequency and converts at it. `healpix_map_to_point_arrays`
  with `observation_frequencies` finds `freq_index` by the rule, and refuses a
  `freq_index` whose channel is not `frequency`.
- `reference_frequency_hz` of a `pyradiosky_file` (`full` or `subband`) or
  `skyh5_multifile` point file must be one of its channels; it is no longer
  replaced by the nearest channel.
- Through `Simulator.setup()`, a loader's `OffGridFrequencyError` arrives inside
  `SkyLoadAggregateError` (catch that, or read its message).
- `prepare_sky_model(..., frequencies=...)` puts every model's sampled data on
  `frequencies` first (all representations, hybrid included) and takes
  `frequency_match_tolerance_hz`. `regrid_healpix_model(frequencies=...)`
  selects matching channels instead of requiring an identical axis.
- `pyradiosky_file`: a `full` file (point or HEALPix) is matched by the rule,
  not by pyradiosky's `isclose` (which also allowed a relative 1e-5, about
  1 kHz at 100 MHz); a `subband` point file given frequencies is interpolated
  at load with pyradiosky's cubic rule, as its HEALPix files already were.
  Without frequencies a point file keeps its own grid, as before. A `subband`
  file of fewer than 4 channels asked at any frequency needs
  `frequency_resampling: loglog` or `nearest`.
- `skyh5_multifile`: requested frequencies may be a subset of the files'
  channels; each must match within the tolerance (no relative slack).
- `fits_image`: a cube keeps only the planes the observation asks for. A 2-D
  image with no `FREQ` axis observed at several channels needs
  `image_spectrum: flat`, or `image_spectrum: power_law` with
  `image_frequency_hz` and `image_spectral_index` (the index of the image's
  `BUNIT` quantity). One channel needs nothing.
- `pyradiosky_file` reading a skyh5 file that `save_skyh5` wrote with a
  piecewise spectrum, validity bounds, a polarization table or a rotation
  measure now restores them, as `load_skyh5` does; before, it returned the
  reference-segment power law without them.
