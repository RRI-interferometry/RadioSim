# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

NOTE: Never think about backward compatibility in the code when doing edits, or adding features until told to do so. We are in beta right now and there are no users. So it doesn't matter if we are doing breaking changes. 

## Project Overview

**RadioSim** is a Python package for simulating radio interferometer visibilities using the RIME (Radio Interferometer Measurement Equation) with full polarization support and multiple sky models. Version 0.5.0 (Beta), Python 3.11+. Two simulators are registered: the direct-sum `rime` solver, which routes its array work through a selectable NumPy/JAX/Dask backend with one kernel compiled under JAX, and the `mmode` solver, which runs only its dense stages on that backend. One NVIDIA GPU (RTX 3090) has been measured for `rime` — see Implementation Status below.

## Implementation Status (read this first)

RadioSim is mid-build, but the Jones surface is no longer part of what is missing. When working here, assume:

- **Jones terms**: every exported term implements real physics and declares `term_status: "implemented"`. There are no identity stubs, and both evaluation contracts (`JonesTerm.compute_jones_batch`, `JonesBaselineTerm.compute_baseline_factor`) are `@abstractmethod`, so a class without physics cannot be constructed. The forward model reflects **K** (geometric phase, a per-baseline *function* `geometric_phase()`, not a class), **E** (the canonical `BeamSystem`, reached through a private solver-owned adapter), **C**/**H** (`ReceptorConfigJones` / `BasisTransformJones`, always in the chain; the default unrotated linear array has `C=P` and `H=I₂`), **P** (the receptor-frame rotation, solver-owned and set through `receptors.frame` and the mount type, never through `jones:`; it enters the chain only when the frame is `az_za` or `ludwig3` and rotates at least one antenna, and under `celestial` its angle is zero and it is left out), plus the eight chain terms a `jones:` config section enables — **G**, **B**, **Rc**, **Kd**, **X**, **D**, **T**, **Z** — and the two baseline-dependent Hadamard terms **M** and **Q**. Omitting `jones:` selects the empty optional-term inventory; it does not remove **E**, **C**, **H**, **P**, or **K**. Polarized linear results changed relative to earlier releases; see `docs/migration_guide.md`. A `jones:` block whose resolved parameters would make its term exactly the identity is *rejected*, not silently accepted.
- **Backends**: `ArrayBackend` (NumPy/JAX/Dask), `get_backend()`, and `list_backends()` are complete, and **both** direct-sum (`rime`) solvers — `core/visibility.py` and `core/visibility_healpix.py` — route their Jones chain, geometric phase, coherency construction, contraction, and accumulation through the backend. Accumulation is per-time block assembly (`backend.stack`), not per-cell `set_at`. The direct-sum solvers compile exactly one kernel: `core/contraction.py`'s contraction, batched over baselines and over cells (one frequency channel of one time step each), via `ArrayBackend.compile` (`jax.jit` on the JAX backend); the m-mode solver compiles its two dense stages; `core/contraction.py` and `core/mmode/solver.py` are the only `backend.compile` call sites in `src/`. NumPy and Dask sum sources pairwise in an index-fixed order (`folded_sum`, through `ArrayBackend.stable_sum`); JAX uses XLA's reduction. The compiled leaf is shared by every solver call in a process, and `uvw/lambda` is formed on the host. **One GPU has been measured end to end** (2026-12-14, RTX 3090 through the Linux `gpu` environment, `pixi run -e gpu bench-gpu`): faster than NumPy on larger problems (1.9x at 37 antennas and 1000 sources, 4.2x at 127 antennas, 7.0x at 100 000 sources, 8.3x on HEALPix `nside: 64`) and slower on small ones (every `bench-gpu` workload, 7 antennas, 37 antennas with 100 sources), within `rtol=1e-12` of NumPy at `double`. Every time step is still prepared, and each channel's Jones chain evaluated, from host-side Python; blocks of channels, and of consecutive time steps that fit one kernel call (at most four on JAX, one on Dask), are then contracted together. That host-side work dominates small GPU runs; astropy transforms, horizon masking, Planck conversion and pyuvdata beam interpolation are host-side by design; the standard gates use CPU-only JAX. Benchmarked JAX-CPU runs have been slower than NumPy; batching channels and time steps made JAX-CPU faster on some problems and slower on others (methodology, GPU table and the channel- and time-batch sections: `docs/user_guide/backends.rst`; reproduce with `pixi run bench`). Backend *correctness* parity: JAX-CPU within `rtol=1e-12` (measured: at most 7.1e-16 of max|V| on 37 double documents); GPU within it too (largest 1.8e-14 of max|V|), and `single` on a GPU needed `precision=HIGHEST` in `JAXBackend.matmul` to avoid TF32; Dask computes on Dask arrays (`backend: dask` requires `execution.dask.chunks`: `whole_array` or the largest chunk in bytes, no default) and was bit-identical to NumPy under `whole_array` and a 4096-byte limit in all 12 measured public-path cases (point/HEALPix/hybrid × polarized or not × with or without `jones:`), while 64-byte chunks split the source sums and differed by up to 2.3e-16 of max|V| (see `docs/user_guide/backends.rst`); backend *performance* is a roadmap item (Dask was about 11× slower than NumPy in one small orientation run). `backend: jax` requires `execution.jax.device` (`cpu`, `gpu`, `tpu` strict, or `runtime_default`, the JAX runtime's default device; refused with any other backend; only `cpu` with `simulator: mmode`; `--jax-device` / `SimulationOverrides.jax_device`), and with `gpu` or `tpu` also `execution.jax.device_index` (the JAX id; refused with `cpu` and `runtime_default`; an absent id is refused at setup; `--jax-device-index` / `SimulationOverrides.jax_device_index`). Validation never imports JAX; an absent device is refused at `Simulator.setup()`. `actual_backend` names the live device, e.g. `jax-gpu-cuda:0[NVIDIA GeForce RTX 3090]`. The `mmode` solver runs its dense stages (`contract_per_m_block`, `synthesize_time_series`) on the selected backend in the blocks of `schedule_mmode_blocks`: on a compiling backend each is one compiled leaf shared per compile scope (`_dense_block_leaf`, `_dense_synthesis_leaf`; the packed axis is zero-padded so every `m` shares one executable), on NumPy and Dask the uncompiled per-channel route; everything else is host NumPy, and NumPy stays the reference.
- **Thermal noise**: a `noise:` section adds noise to the finished cube as a post-solve stage in `Simulator.run()` (`core/noise.py`, config in `io/noise_config.py`). It is not a Jones term and never enters a solver or `core/mmode/`. Formula per correlation: `E|n|^2 = P_pa P_qb / (dnu tau)` in the `sum` convention, receiver power `SEFD/2` per receptor; `sky_temperature: run_autocorrelations` adds the run's own noiseless parallel-hand autos (solved internally and not published when the selection lacks them; under `mmode` that is a second certified solve). Generator: NumPy Philox4x32-10 counted by (time index, channel index, antenna p, antenna q, product), identical across backends, workers and selections. Result fields `noise`, `noise_sigma`, `noiseless_visibilities`; `weights` stay a sample count; `scientific_sha256` covers noisy cube + record + sigma and the record names `noiseless_scientific_sha256`. A document without `noise:` keeps both fingerprints (the section is dropped from the document dump and the resolved echo when absent). `noise.model` is required: `independent`, `baseline_covariance` (the four products of one baseline correlated, strong-source term included, different baselines independent) or `array_covariance` (every two products of the array; pairs the selection drops are solved internally). The correlated models draw `L W L^H / sqrt(N)` from the same stream, in elementwise NumPy without BLAS so the bits do not depend on a thread count; `noise_sigma` is the same marginal sigma under all three, and the record gains a `covariance` key for the two correlated ones only. Receiver values may be shared or per receptor, and `effective_area_m2: from_beam_solid_angle` integrates the run's own beam composed with each antenna's resolved `C`. A single-feed antenna takes a shared value only. `noise.generator` is required: `radiosim.philox4x32-10.box-muller.v1`, or `oskar.philox4x32-10.box-muller.v1`, which draws the noise of an OSKAR `pol_mode Full` run with the same seed (OSKAR's key, counters and Box-Muller; agreement measured at 2 ulp in double precision on macOS arm64, not bit-for-bit, because OSKAR's build calls a combined sine-cosine routine). The OSKAR generator takes only `independent`, `sky_temperature: excluded`, linear receptors with one value per antenna, even channels and one sample size, and its own `autocorrelations` values `oskar_noise_and_bias` (mean `sqrt(2)` times RadioSim's) and `oskar_noise_only` (an OSKAR drift scan); the rest is refused with `noise_oskar_*` codes. It applies to the native cube (OSKAR = 2 x RadioSim), not to exported files, which store the conjugate.
- **Ionosphere (`Z`)**: `jones.Z.tec` has four kinds: `constant`, `gradient`, `turbulent` (seeded von Karman/Kolmogorov Fourier-mode screen in `core/jones/ionosphere_screens.py`, evaluated exactly at each pierce point, Philox4x32-10 under its own key; optional frozen-flow `drift` from an absolute `reference_epoch_utc`) and `ionex` (IONEX 1.x maps read by `core/jones/ionex.py`, the file's own layer, required time and spatial interpolation and `slant_mapping` (`thin_shell` or CODE's `modified_single_layer`), file enters `jones_sha256` by SHA-256). A Kolmogorov screen's structure function falls short of the pure law by `0.6706 (2 pi r / L_max)^(1/3)`. A `gradient` requires `evaluated_at` (`pierce_point_shell`, `pierce_point_ground_projected` or `antenna`), and takes a drift only with `faraday_from_tec` (a translated linear gradient cancels in every correlation through the phase alone). Ionospheric RM is either configured (`faraday`, one number per antenna) or derived (`faraday_from_tec`: `K_F sTEC B_par` per antenna, direction and time, with the IGRF-14 field from `core/jones/geomagnetic.py` and its packaged, hash-checked coefficient table), never both. The plasma constants are CODATA 2022 values in `core/jones/plasma.py`.
- **Gains and troposphere**: `G`, `B` and `Kd` take seeded draws (`core/jones/draws.py`); `G` also takes per-feed time models, a fluctuation process (`ornstein_uhlenbeck` requires `sampling: slot_hold | exact`) and gain tables (`core/jones/gain_table.py`, `unused_antennas` required). `T` takes an explicit zenith delay or the Saastamoinen one from surface weather carried to each antenna's height, and its opacity may come from ITU-R P.676 (`core/jones/gaseous_absorption.py`, 1 to 350 GHz). `M` on an autocorrelation must be Hermitian positive semidefinite; a single-feed antenna's one product only non-negative.
- **Receptors**: besides the ideal `basis` + `feed_rotation_deg` pair, an antenna may declare a general `feeds` pair (two ellipses, not necessarily orthogonal) or a `single_feed`; either may be tabulated against frequency with a `frequency_table` (required `interpolation`: `exact`, `linear_angles`, `linear_response`; off-table channels refused unless `outside_table: hold_edge_value`). `C` is then the declared response rows (per channel when tabulated), not necessarily unitary, and `H = I₂`: products are reported natively under the declared labels. Squint composes with `C⁻¹` for a general pair. A product a single feed cannot form is flagged, zero weight and NaN. `D` and `X` refuse a run with a single-feed antenna. Pyuvdata exports (UVData, UVFITS, MS) and `mmode` refuse all three forms, and full-efield beams all but an ideal, untabulated single feed on a BeamFITS file, which reads the file row of its own label. A tabulated antenna's `feed_rotation_rad` / `feed_angle_rad` are NaN; read `ResolvedReceptor.feed_table`.
- **Stated choices without defaults**: besides the ones above, a document must give `obs_time.exposure_rule` (`full_cadence` | `clip_last`) for a UTC interval, `time_convention` (`exp_plus_i_omega_t` | `exp_minus_i_omega_t`) on a BeamFITS block whose file has complex samples (refused for an all-real file; applied as a conjugation inside `core/beam/fits.py`, never in a solver), `position_frame` on a VizieR catalogue other than 3C, `source_sizes` on LoTSS, `linear_polarization` on NVSS, `antenna_geometry` (`per_antenna` | `array_reference`, the latter with a required `array_reference_tolerance` that a derived worst-case error bound is compared with at evaluation) on `jones.T`, `jones.Z` and on `receptors` with an `az_za` or `ludwig3` frame (`core/jones/antenna_geometry.py`; the beam `E` and the horizon mask stay at the array reference under both), `cmb_brightness` and (for Haslam) `haslam_spectral_index` on a pygdsm map, `visibility.pixel_sum_accuracy` (0.001 to 0.1, the pixel-sum error the HEALPix sampling advice aims at) with `healpix_map` and `hybrid` under either solver, and a reading for an unseeded random sky. A refusal names both readings; never add a silent default to make one go away.
- **`visibility.calculation_type`**: removed before v1.0. It validated `direct_sum` and `spherical_harmonic` and nothing read either value; `spherical_harmonic` was rejected during config validation and never reached the runtime. The solver strategy is selected by `execution.simulator`, whose accepted values are exactly the keys of the simulator registry (`rime` and `mmode`). A document that still sets the removed key is rejected with guidance naming the replacement. The m-mode solver arrived as exactly that kind of registration (`mmode`), not as a value on the removed field.
- **m-mode solver**: `execution.simulator: mmode` is registered and runs end to end for scalar and full-Stokes point, Gaussian, HEALPix and hybrid skies (a HEALPix map enters as its non-zero pixels, each a delta function carrying the flux density the rime HEALPix solver converts it to; RING, NEST and sparse maps; `icrs` and `galactic` Q/U carried into the frozen CIRS basis), every point spectrum the rime solver evaluates (power law, piecewise, sampled per-channel, log-polynomial, ordinary-polynomial, with validity bounds, polarization tables, a rotation measure and fixed-in-Jy rows, all through the rime point solver's own `tabulate_source_arrays` and `evaluate_point_flux_at_freq`), scalar beams (aperture physics included) and full-efield beams (`short_dipole`, FITS `uvbeam_peak_common_v1`), `beams.squint` and `beams.pointing`, all three `receptors.frame` values (`celestial`, `az_za`, `ludwig3`), and every Jones term that is fixed to the antennas or to the ground (`_jones_stationarity_issues` in `core/mmode/solver.py` is the allow-list, by resolved class; a term added later is refused with `mmode_public_jones` until it gets a rule). `UnsupportedConfigError` at `run()` rejects a time-varying `G` (`mmode_static_gain`), `Q.time_smearing` (`mmode_time_smearing`), a drifting `Z` (`mmode_ionosphere_drift`), IONEX maps that change (`mmode_ionosphere_ionex`), a field epoch `observation_time` (`mmode_ionosphere_field_epoch`), `T` with a sky that reaches the horizon (`mmode_troposphere_horizon`), `beams.model.offset_reflector` (`mmode_offset_reflector`), general feed pairs and single-feed antennas (`mmode_single_feed`), and malformed or over-extended Gaussian shapes (`mmode_point_morphology_malformed`, `mmode_gaussian_extent`). Config validation requires `mmax < 2 * quadrature_nside` (`mmode_quadrature_azimuth`: the transfer grid's 4 * nside azimuths alias m = 2 * nside onto its negative). These checks run after setup but before solver computation; config validation alone does not establish support. Every sky is a sum of deltas, so the kernel is free wherever no visible source goes, and three continuations use that: a source that stays up all day takes the horizon-free transfer (`_horizon_classes`; only rising and setting ones take the horizon's step, integrated on `horizon_quadrature_grid`, and ones that never rise are left out); `Z`, squint and pointing are folded below the lowest source (`folded_directions`) and `T` continues `1/sin(el)` there (`continued_mapping_sine`, order from `lmax`), and on the 35 deg fixture at `lmax` 16 all of them fail the recorded tiers 1a and 1b at `quadrature_nside` 8 and pass them at 16, with the accuracy bound the same to 5e-7 of the largest visibility (a 10 deg beam tilt is the exception: 0.053 at 8, 0.037 at 16). For `T` (`simple` mapping, `quadrature_nside` 32, two polarized sources at latitude -50 on the 4 m fixture) the recorded bound was 6.5e-4 of the largest direct visibility with the lowest source at 22.5 deg (`lmax` 16), 9.6e-5 at 20 deg (24), 3.7e-5 at 15 deg (40) and 3.9e-5 at 12.5 deg (48); and a receptor basis's singular points (the celestial poles for `celestial`, the zenith for `az_za`) are windowed out of polarized kernels (`_singular_point_windows`). None of the three may ever change the kernel at a source direction. A static `turbulent` screen is split exactly (`background_screen_context`, `ScreenQuadrature`): its uniform background takes the harmonic path, and its fluctuation is integrated along each source's own track by the certificate's dense direct cubes (about 1e5 nodes per exposure, threads from `execution.solver.workers`) and added to the production cubes; the certificate refuses a screen too strong for the frozen frame (0.1 TECU rms at 10 km and 50 MHz is at the limit on 4 m baselines). `execution.mmode.deficit_tolerance` is required (a fraction of the largest direct visibility, or `recorded_only`). A polarized m-mode run must name `receptors.frame`. The gate (`sci004_two_tier_direct.v6`, `MModeTruncationGateFailed`; v5 records are refused) measures the horizon-free and the production quadrature shells against 1e-8 (tiers 1a, 1b) and the horizon-free cube at `lmax` and `lcheck` against the exact horizon-free direct sum (tier 1c); tier 2 measures the published cube at every cell against the certificate's 128-node direct sums, frozen (`deficit_max_jy`) and operational (`operational_deficit_max_jy`), and passes when the operational one (`accuracy_bound_jy`) is within `deficit_tolerance` of the largest frozen direct visibility (`recorded_only`: recorded, deciding nothing). The deficits at `lmax/4` and `lmax/2` are a recorded diagnostic and decide nothing (v5 required them to halve and refused the more accurate of two runs). Tiers 1a, 1b, 1c are recorded (`tier_1a_pass` to `tier_1c_pass`) and decide nothing; the decision is the frame certificate plus tier 2 (owner decision of 2026-12-24). A pass certifies that every cell of the noiseless cube lies within `accuracy_bound_jy` of the reference direct sum and that the bound is within the tolerance (a `noise:` section adds its noise after the gate, which never sees it). The record is stored (`direct_gate`, the snapshot's last key) and bound into `provenance_sha256`; it is projected out of `scientific_sha256` (owner decision of 2026-12-14). Known limits, measured: rising and setting sources pass the certificate but carry differences of 5 to 23 per cent of the largest visibility at `lmax` 32 and 16 on 4 m baselines at 50 MHz, not always smaller at a larger `lmax`, and a source whose track runs beside the horizon keeps almost half of its largest visibility unresolved (0.481 at `lmax` 16 and 0.473 at 32 for an unpolarized source at Dec -59; 0.494 and 0.465 for a polarized one at Dec +59; latitude -30.7 deg); polarized `celestial` needs `lmax` 32 for a tier-1c residual within 1e-3 with a source 22 deg from the pole and 48 at 15 deg, `az_za` 24 at 31 deg from the zenith (`ludwig3` and full-efield beams have no such limit); a full-sky `nside` 4 map passes the certificate with a deficit of 0.11 at `lmax` 16 and 0.07 at 32; every non-zero pixel is a ledger row that the certificate and the direct oracle integrate, so the cost grows with the pixel count. The frame model `radiosim.frozen-cirs-rigid-era.v2` freezes CIRS at mid-cycle and applies diurnal aberration in the ground frame; v1 is refused. The harmonic convention literal is `radiosim.shaw-polarized-harmonics.v2` (the package's spin labels are opposite to Goldberg's); v1 is refused. Use `rime` for rejected inputs. `core/mmode/{frame,solver,time,transfer}.py` hash their own source bytes into the frame certificate, so any edit to them (even a docstring) changes every m-mode `scientific_sha256`.

## Development Commands

All commands use **pixi** (manages the conda environment automatically).

**IMPORTANT**: `pixi run pytest` does NOT work — `pytest` is not directly on the pixi PATH. Use `pixi run test` (the pixi task) or `pixi run python -m pytest` instead. To pass extra args to pytest through the task, use `pixi run test -- <args>`.

```bash
pixi run test                                        # Run all tests
pixi run test -- tests/unit/test_core/test_sky_model.py  # Specific file
pixi run test -- tests/unit/test_core/test_sky_model.py::TestClassName::test_name  # Single test
pixi run test -- -k "keyword"                        # Filter by keyword
pixi run test -- -v --tb=short                       # Verbose with short tracebacks
pixi run test -- -m "not slow"                       # Skip slow tests
pixi run test -- -m gpu                              # GPU-only tests (currently selects none)
pixi run test -- -m integration                      # Integration tests
pixi run test -- --cov=radiosim --cov-report=html      # With coverage (target: 70%)

pixi run bench                                       # Reproducible backend benchmarks (marked performance+slow; never gates)
pixi run catalogue-health -- --vizier-host vizier.cfa.harvard.edu  # Network check of the served catalogue tables/columns (never gates)

pixi run format                                      # Format (ruff format)
pixi run fix                                         # Lint + autofix (ruff check)
pixi run typecheck                                   # Type check (Pyright, against the checked-in error ceiling)
pixi run doctest                                     # Docstring doctests, scoped to src/radiosim

pixi run radiosim --config config.yaml                 # Run simulation from YAML
pixi run radiosim validate config.yaml                 # Validate config
pixi run radiosim init                                 # Generate config template
pixi run radiosim runs list --state running            # Recorded runs on this machine (also: show RUN_ID, cancel RUN_ID, resume RUN_ID)
pixi run radiosim simulate --antenna-layout antenna_layout_examples/hera_5.txt --frequencies 100,150,200 --telescope-name HERA --default-diameter-m 14 --latitude -30.72152612 --longitude 21.42830383 --height 1051.69 --start-time 2025-01-01T00:00:00 --channel-widths-mhz 1,1,1
```

Shorthand pixi tasks: `pixi run test`, `pixi run lint`, `pixi run fix`, `pixi run format`, `pixi run typecheck`, `pixi run doctest`.

### CPU budget on this machine (mandatory for every session and subagent)

Owner's rule of 2026-12-23: **all RadioSim work on a developer machine together uses at most 5 cores**, across every session, subagent and worktree, whatever is running (tests, scripts, benchmarks, profiling, docs builds). One session using 5 while another runs is over the budget.

- Run every local command that computes through the wrapper in the main checkout: `/Volumes/ExternalDrive/Projects/RadioSim/tools/run_limited.sh -- <command>`. It waits for a free slot out of five (shared by all sessions through `~/.cache/radiosim-cpu-slots`), sets every numerical library to one thread per process, and frees the slot on exit. Use the main checkout's copy by its absolute path, from worktrees too.
- A command that starts N processes takes N slots: `tools/run_limited.sh -k 2 -- pixi run python -m pytest -n 2 --dist worksteal <paths>`. Never pass `-n auto` locally, and never more workers than slots. Keep `execution.solver.workers` within the slots held.
- When several sessions are active, take 1 or 2 slots, not 5, so the others are not starved.
- Anything longer than about five minutes belongs on the homelab through Slurm, where the scheduler owns the cores and this budget does not apply. It does not apply on CI runners either.
- JAX on CPU starts its own thread pool, which the wrapper does not cap: count a JAX-CPU run as the cores it really uses, or run it on the homelab.

### Test routine (mandatory for every session and subagent)

Measured on 2026-12-01: a serial run of `tests/characterization` took over 90 minutes, and the m-mode tests each run a full single-core solve. Follow these rules on every test run:

1. **Always run in parallel, inside the CPU budget above.** Locally, call `tools/run_limited.sh -k N -- pixi run python -m pytest -n N --dist worksteal <paths or filters>` with N at most 5 (less when other sessions are active). `pixi run test` adds `-n auto --dist worksteal`, which is for CI runners and the homelab only. Never run a test folder or the whole suite serially. A single test id may run without `-n`.
2. **Run only the affected tests while iterating.** Select the test files for the code you changed. Run the full suite once, at acceptance, not on every iteration.
3. **Run the m-mode tests only when they are relevant.** They are the slowest tests in the suite. Run them when the change touches `core/mmode/`, `simulator/mmode.py`, `core/result.py`, or anything those import, and in the full run at acceptance.
4. **Do not leave a test run in the background when your turn ends.** Wait for it, read the result, and report it. A failed or cut-off run is reported as such, never as a pass.

**Note**: Do NOT run `pixi run typecheck` unless explicitly asked — it is slow and not part of the standard workflow.


## Architecture

```
┌──────────────────────────────────────────────────────┐
│  USER API LAYER: api/simulator.py (Simulator class)  │
├──────────────────────────────────────────────────────┤
│  ALGORITHM LAYER: simulator/ (rime, mmode)           │
├──────────────────────────────────────────────────────┤
│  PHYSICS LAYER: core/* (RIME, Jones, sky models)     │
├──────────────────────────────────────────────────────┤
│  HARDWARE LAYER: backends/* (NumPy, JAX, Dask)       │
└──────────────────────────────────────────────────────┘
```

Source lives in `src/radiosim/`. Tests live in `tests/` under `unit/`, `integration/`, `characterization/` (golden fingerprint pins), `performance/` (benchmarks; never gates), `crossvalidation/` (the optional `crossval` and `crossval-<simulator>` environments; `.github/workflows/crossval.yml` runs the first weekly), plus the shared `fixtures/` and `support/` helper packages. `simulators/` is **not** package code: it holds 41 third-party simulator checkouts as git submodules for reference reading, excluded from the wheel and from Ruff. A plain `git clone` does not fetch them — they arrive only with `--recursive` or `git submodule update --init`, and cost roughly 3.9 GB checked out. Key entry points:

- **`api/simulator.py`** — `Simulator` class: `from_config()`, `setup()`, `run()`, `plot()`, `save()`. Recommended entry point.
- **`cli/main.py`** — Click-based CLI. Primary mode: `radiosim --config config.yaml`. Subcommands: `simulate`, `init`, `validate`, `status` (a network and service reachability check, not a run status), `runs` (`list`/`show`/`cancel` of recorded runs, in `cli/runs.py`), `view` (`cli/view.py`: a self-contained HTML page for a finished result file or run directory, built by `visualization/result_viewer.py`), `config-builder` (writes the static config builder page; `cli/config_builder.py`, page generator in `visualization/config_builder/`). `cli/workflow.py` holds error rendering, validation summaries and the staged output workflow.
- **`jobs/`** — the job layer (no server, daemon or socket): `ids.py` (run ids, `SimulationResult.run_id`, in neither fingerprint), `record.py` (the per-run status record `radiosim.run-record.v1`, atomic replace, stale detection by pid and process start time), `paths.py` (runs directory: `--runs-dir`, `RADIOSIM_RUNS_DIR`, else `$XDG_STATE_HOME`/`~/.local/state/radiosim/runs`, refused when `HOME` is ambiguous), `lifecycle.py` (`job()` context and `run_cli_job`, signal handlers, cancel token, notification), `hooks.py` (the only module the solvers import: `report_time_steps`, called from `core/contraction.py::time_blocks`; `checkpoint_pass`, entered by `execute_time_blocks`, and `checkpoint_share`, asked by each solver's `_time_range`; the active job travels in a `ContextVar` that `execute_time_blocks` copies into workers), `checkpoint.py` / `identity.py` / `resume.py` (row J2: per-time-block checkpoints with `--checkpoint-every`, cut only after a whole kernel block, in `<runs-dir>/<run-id>.partial/`; the identity digests a resume must match; `radiosim runs resume` and its exit statuses 3 to 9; a resumed result is bit-identical, same run id; m-mode refuses checkpoints). Every CLI run is recorded; `Simulator.run()` records only inside `job()`. m-mode reports its phase only (no hook in the governed sources). User guide: `docs/user_guide/jobs.rst`.
- **`io/config.py`** — Pydantic v2 config classes. Top-level: `RadioSimConfig`. Loaded via `load_config()`.

### Core Physics (`core/`)

- **`visibility.py`** — Core RIME: `V_pq = Σ J_p @ C @ J_q^H` for point sources. A Gaussian source needs `visibility.gaussian_source_model` (required at setup under `rime`): `flat_envelope` (tangent-plane Fourier envelope) or `sphere_exact` (`core/gaussian_sphere.py` expands it into quadrature nodes, the model `mmode` integrates)
- **`visibility_healpix.py`** — RIME for HEALPix diffuse maps (requires a populated `sky.healpix` payload). `visibility.healpix_pixel_measure` is required for a document with a HEALPix component under either solver: `catalogue_flux` (catalogue pixel area) or `apparent_brightness` (area times the aberration Jacobian, `core/apparent_tangents.py::apparent_solid_angle_ratio`); `mmode` accepts only `catalogue_flux`
- **`polarization.py`** — Stokes ↔ Coherency with 1/2 factor: `B = (1/2) × [[I+Q, U+iV], [U-iV, I-Q]]` (IAU Stokes V)
- **`polarization_basis.py`** — the single canonical correlation-coordinate table: `PolarizationBasis` (`linear_xy` / `circular_rl`), labels, AIPS codes in both canonical and file order, pyuvdata feeds, `basis_for_correlations()`, `parallel_hand_indices()`
- **`receptor.py`** — `resolve_receptors()`, `ResolvedReceptorSet`, typed receptor errors; owns the receptor vocabulary (`receptor`, `feed`, `basis`, `feed_rotation`) and the general-pair and single-feed responses
- **`instrument.py` / `instrument_resolution.py`** — Canonical frozen instrument models and source-aware resolution; strict source loaders live in `io/instrument_sources.py`
- **`baseline_resolution.py`** — Generates and selects canonical frozen baselines
- **`observation.py`** — Observation context (time, location, pointing)
- **`precision.py`** — `PrecisionConfig` with presets: `.single()`, `.mixed()`, `.double()`, `.extended()` (the older names `standard`, `fast`, `precise`, `ultra` are gone)
- **`runtime_config.py`** — deeply immutable post-resolution runtime values (absolute paths, exact frequency samples, frozen precision)
- **`time_grid.py`** — canonical UTC integration coordinates (`ObservationTimeGrid`): exact instants rounded once to two-part Julian dates, with a required `exposure_rule`
- **`phase_center.py`** — canonical phase-centre identities: `PhaseCenter` (fixed zenith drift, the default) and `TrackedPhaseCenter` (`visibility.phase_center: {kind: tracked}`, fixed RA/Dec in `icrs` or `fk5`; `rime` only, refused for `mmode`)
- **`instrument_adapters.py`** — owned runtime instrument state and the narrow solver adapters (`SolverInstrumentView`)
- **`jones_terms.py`** — `resolve_jones_terms()`, run once in `Simulator.setup()`: the one frozen per-run Jones inventory (`ResolvedJonesTerms`)
- **`hybrid.py`** — the sky-representation compatibility gate and the hybrid point + HEALPix component summation
- **`solver_partition.py`** — deterministic time-axis worker partitioning for the direct-sum solvers
- **`source_bucketing.py`** — private host-side source-axis bucketing for the compiled contraction
- **`noise.py`** — thermal noise: RadioSim's and OSKAR's Philox4x32-10 generators, receiver tables, beam-derived effective area, the independent and correlated models, `ThermalNoisePlan` (the post-solve stage)
- **`result.py`** — immutable `SimulationResult` models, the tagged solver-provenance record (`rime` / `mmode`), and the `scientific_sha256` / provenance fingerprints
- **`mmode/`** — the m-mode forward model: `solver.py` (`solve_mmode`, frame certificate, two-tier truncation gate), `frame.py` (frozen CIRS frame and horizon census), `time.py` (exact-turn ERA grid), `harmonics.py`, `sky.py`, `transfer.py`, `types.py`; receptor frames and full-efield beams enter through `_frozen_basis_maps`, Gaussians as integrated clouds, and point spectra through the shared evaluator (`_point_stokes_per_channel`). See Implementation Status
- **`observability/`** — renderer-neutral observability planner (location + time + beam + sky → plan) behind `Simulator.plot_observability()`

### Sky Model (`core/sky/`)

`SkyModel` (frozen Pydantic dataclass in `containers/model.py`) is the central data container. It holds two optional payloads — `sky.point` (`PointSourceData`) and `sky.healpix` (`HealpixData`) — and a model may carry either or both ("hybrid"). The package is organized into subpackages (NOT the flat layout previously documented):

- `containers/` — frozen dataclasses: `model.py` (`SkyModel`), `point.py` (`PointSourceData` + `PointMorphology`/`PointPolarization`/`PointMetadata`/`PointSpectrum` sub-blocks), `healpix.py` (`HealpixData`, with first-class sparse support: `hpx_inds`, `is_sparse`, `require_dense`, `to_dense`, NEST↔RING `reordered`), `spectral.py`, `footprint.py`, `provenance.py` (`SkyProvenance`), `constants.py`. (There is no `containers/data.py` — container arrays are read-only after construction, enforced by `_shared._freeze`.)
- `loaders/` — module-level loader functions registered via `loader_registry.register_loader(...)` (there is no free `@register_loader` symbol; the internal `LoaderRegistry.register` is private).
- `registry/` — loader registry (`core.py`, `facade.py`) + catalog metadata (`catalogs.py`).
- `operations/` — mutation-free transforms (`operations.py`), `factories.py`, `convert.py`, `region.py`. Also `subtraction.py` (bright-source subtraction), `frame_conversion.py` and `polarization_frame.py` (frame changes with linear-polarization rotation), `frequency_grid.py` (frequency resampling), `inpainting.py`, and `parallel.py` (parallel sky loading).
- `combine/` — `prepare_sky_model()` (public) wraps `_combine_models()` (internal); includes physical-disjointness checks and optional `assume_disjoint` escape (skips double-count rules only; monopole checks still run). There is **no** `combine_models()`.
- `diagnostics/`, `recipes/`, `support/`, `io/` — subpackages have populated `__init__.py` with selective re-exports; `support/healpy.py` provides lazy healpy access so point-only import paths do not load healpy at module load.

Use typed loader functions from `radiosim.core.sky.loaders` for programmatic work, factory functions `create_from_arrays()` / `create_test_sources()` for constructed models, and `prepare_sky_model()` for combining/materializing.

| Loader file | Registered names | Representation |
|-------------|-----------------|------|
| `loaders/vizier/point_catalogs.py` | `gleam`, `mals`, `lotss`, `vlssr`, `tgss`, `wenss`, `sumss`, `nvss`, `3c`, `vlass` | `"point_sources"` |
| `loaders/vizier/racs.py` | `racs` (CASDA TAP) | `"point_sources"` |
| `loaders/bbs.py` | `bbs` | `"point_sources"` |
| `loaders/diffuse.py` | `diffuse_sky` (aliases: `gsm`, `gsm2008`, `gsm2016`, `lfsm`, `haslam`), `pysm3` | `"healpix_map"` |
| `loaders/fits.py` | `fits_image` | either |
| `loaders/extragalactic.py` | `extragalactic_point_sources` (aliases: `eps`, `mittal2024`) | either |
| `recipes/realistic_foreground.py` | `realistic_foreground` | `"healpix_map"` |
| `loaders/pyradiosky.py` | `pyradiosky_file` | either |
| `loaders/skyh5_multifile.py` | `skyh5_multifile` | either |
| `loaders/synthetic.py` | `test_sources`, `poisson_confusion` | either |

Loader registry metadata is the single source of truth for config fields, aliases, network services, source category, and source representation. Catalog parameter tables live in `registry/catalogs.py` (registry fields such as `config_section`/`use_flag` are derived from catalog entries); physical constants in `containers/constants.py`. Import from `radiosim.core.sky.registry` package root, not submodule paths. NEST ordering is fully threaded through convert/combine/subtract/regrid/region paths; diffuse loaders remain ring-native with explicit `order_in/out` on `ud_grade`.

Canonical representations (`SkyFormat` enum):
- **`SkyFormat.POINT_SOURCES = "point_sources"`** — columnar `PointSourceData` arrays: `ra_rad`, `dec_rad`, `flux`, `spectral_index`, `stokes_q`, `stokes_u`, `stokes_v`, `ref_freq`, plus optional morphology / polarization / metadata / per-channel `spectrum` sub-blocks.
- **`SkyFormat.HEALPIX = "healpix_map"`** — `HealpixData` `maps` of shape `(n_freq, npix)` (Kelvin) plus `frequencies`, `nside`, optional `q/u/v_maps`, and optional sparse `hpx_inds`.

`SkyModel` is frozen — mutate via `.replace(**changes)`. There is **no** `source_format` / `available_formats`; use `SkyModel.formats` (a `set[SkyFormat]` derived from which payloads are populated). Access payloads through `sky.point` / `sky.healpix`; do not add top-level passthrough properties.

Key API: `load_diffuse_sky()` requires `frequencies=np.ndarray` or `obs_frequency_config=` (not a single float). Use `materialize_healpix_model()` to convert point sources to HEALPix and `materialize_point_sources_model(lossy=True)` only for explicit HEALPix→point conversion. Access maps via `HealpixData.get_multifreq_maps()` / `get_map_at_frequency()`. All loaders and factory functions require `precision=PrecisionConfig(...)`.

### Jones Matrix Framework (`core/jones/`)

`core/jones/__init__.py` exports exactly **19 names**: three base classes (`JonesTerm`, `JonesChain`, `JonesBaselineTerm`), thirteen concrete terms, and three non-class exports (`DirectionBatch`, `evaluate_antenna_jones`, `geometric_phase`). **Every exported term implements real physics** (see Implementation Status); `term_status` is `"implemented"` for all of them and there is no `"planned"` value in use.

Evaluation is direction-batched: a term implements `compute_jones_batch()` returning `(n_dir, 2, 2)` for a direction-dependent effect or `(1, 2, 2)` for a direction-independent one, and both solvers call the one shared `evaluate_antenna_jones()` in `evaluate.py` over a `DirectionBatch` (`directions.py`).

**The chain terms** (canonical order `J_p = H_p G_p B_p Rc_p Kd_p X_p D_p C_p E_p P_p T_p Z_p`, leftmost nearest the correlator; K is applied separately by the solver because it is per-baseline):

| Term | File | Class or function | Type |
|------|------|-------------------|------|
| K (Geometric Phase) | `geometric.py` | `geometric_phase()` — a function, not a chain term | per-baseline |
| Z (Ionosphere) | `ionosphere.py` | `IonosphereJones` | DDE |
| T (Troposphere) | `troposphere.py` | `TroposphereJones` | DDE |
| P (Parallactic Angle) | `parallactic.py` | `ParallacticAngleJones` | DDE |
| E (Primary Beam) | `beam/` | canonical `BeamSystem` via a private solver-owned adapter | DDE |
| C (Receptor Config) | `receptor.py` | `ReceptorConfigJones` | DIE |
| D (Pol. Leakage) | `polarization_leakage.py` | `PolarizationLeakageJones` | DIE |
| X (Cross-hand) | `crosshand.py` | `CrosshandJones` | DIE |
| Kd (Instrumental Delay) | `delay.py` | `DelayJones` | DIE |
| Rc (Cable Reflection) | `delay.py` | `CableReflectionJones` | DIE |
| B (Bandpass) | `bandpass.py` | `BandpassJones` | DIE |
| G (Gains) | `gain.py` | `GainJones` | DIE |
| H (Basis Transform) | `receptor.py` | `BasisTransformJones` | DIE |

**The two terms outside the chain**: `baseline_errors.py` holds `BaselineMultiplicativeJones` (M, per-baseline closure error) and `SmearingFactorJones` (Q, time and bandwidth smearing). Both descend from `JonesBaselineTerm`, apply by **Hadamard product** to finished visibilities, and are rejected by `JonesChain.add_term` with a `TypeError`.

Beam internals (the E term): `core/beam/` owns the canonical runtime — `runtime.py` (`BeamSystem`, `load_beam_system()`, plus `ruze_power_efficiency()` / `ruze_voltage_factor()`), `fits.py` (pyuvdata UVBeam, peak normalization, shared/per-antenna assignment), `models.py`, `resolution.py`, `analytic.py` (private scalar analytic evaluators), `aperture.py` (scalar aperture physics: blockage, support legs, Zernike surface), `body_frame.py` (one body-frame definition per mount type), `offset_reflector.py` (offset-reflector cross-polarization), `errors.py` (the beam error hierarchy). `core/jones/beam/` also holds two visualization-side helpers, `analysis.py` (radial profile, nulls and sidelobes) and `projection.py` (Az/ZA to RA/Dec). `core/jones/beam/analytic/` is a package of composable analytic beam *formulae* — aperture shapes (`circular`/Airy, `rectangular`/sinc, `elliptical`), illumination tapers (`uniform`, `gaussian`, `parabolic`, `parabolic_squared`, `cosine`), aperture illumination patterns (`illumination.py`: corrugated horn, open waveguide, dipole over ground plane), and reflector geometries; `compute_hpbw_numerical()` (in `numerical_hpbw.py`) is a diagnostic-only HPBW finder. `BeamSystem` also carries per-antenna deterministic pointing offsets and the Ruze surface-efficiency factor. The accepted E-Jones is **scalar** (`E = e · I2`) except under three subsets: `beams.squint` (analytic mode only), where the runtime composes the generally full `E = C⁻¹ D_b C` (`C⁻¹ = C†` for an ideal pair) from the two oppositely displaced native-feed samples and the antenna's resolved receptor matrix; `beams.model.offset_reflector` (`circular_aperture` only), whose two circular hands sample the scalar pattern at displaced directions; and full-efield UVBeam files under the `uvbeam_peak_common_v1` normalization literal (mutually exclusive with `beams.squint`; `file_normalization: physical` or `solid_angle` rescales a file that is not peak-normalized, feed rows are matched by label, and power, HEALPix, orthoslant, phased-array and three-component files are refused with the reason), where the runtime composes the generally full `E = C† J_native R(ψ(s))` from the file's native-feed complex efield samples via the fixed chain-tangent conversion, the per-direction rotation `R(ψ(s))` from the celestial (North, East) basis into the beam frame's tangent pair (measured to the beam frame's own zenith, so it follows a pointing offset), and the antenna's resolved receptor matrix. A full-efield beam requires a fixed or unspecified mount; alt-az, Nasmyth and equatorial raise `FullEfieldMountError` at setup, since `P` would rotate a second time. The old `AntennaType` class and the named scalar beam types (`airy`, `cosine`, `exponential`) have been removed. The name `short_dipole` returned with a new meaning: `beams.model.kind: short_dipole` is a built-in analytic full-efield crossed dipole that requires linear receptors.

Offset optics (analytic, `E = a·I2 + b·[[0,1],[-1,0]]`, which commutes with every tangent rotation, so no receptor input and no mount limit): `circular_aperture.offset_reflector` (`offset_reflector.py`, the linearized squint-equivalent form around an authored symmetric beam) and `beams.model.kind: offset_dual_reflector` (`dual_reflector.py`, an exact geometrical-optics ray trace of an unblocked offset Gregorian/Cassegrain pair, conic or shaped). Shaped surfaces are solved (Monge-Ampère, Newton on a polynomial basis), not mapped concentrically, because the concentric map is not integrable on an offset pair and hides the cross-polarization shaping adds. Every field is required; a false `compensation: mizuguchi_dragone` claim, a blocked aperture and an unmet prescription raise `DualReflectorError` at load; `mmode` refuses both models. Diffraction, spillover, struts and feed interaction are out of scope by decision: they enter as BeamFITS files (beam guide, "Where geometrical optics stops").

**Terminology (do not mix)**: aperture **illumination** belongs to the beam subsystem and uses `illumination` / `taper` / `edge_angle`; the receiving **receptor** belongs to `core/receptor.py` and uses `receptor` / `feed` / `basis` / `feed_rotation`. Do not introduce `feed`-named identifiers into the beam subsystem or `illumination`-named identifiers into the receptor subsystem.

**Architecture note**: `JonesBaselineTerm` in `baseline_errors.py` is a separate ABC for baseline-dependent effects (M, Q) that apply via Hadamard multiplication, NOT the matrix chain. They cannot be added to `JonesChain`.

**Removed modules**: `faraday.py` (F), `wterm.py` (W), and `element_beam.py` (Ee/a/dE) no longer exist. Ionospheric Faraday rotation is owned by `Z`; intrinsic source RM is applied by the sky model; the direct-sum RIME already carries `w(n-1)` exactly, so a W term would double-count. `docs/migration_guide.md` names the replacement for every removed class.

To add a new Jones term: extend `JonesTerm` (or `JonesBaselineTerm`), implement `name`, `is_direction_dependent`, `compute_jones_batch()` (or `compute_baseline_factor()`), export in `__init__.py`, add the typed config block, and add tests in `tests/unit/test_jones/` — a new term needs an analytic invariant test, a backend-parity case, and an effect-changes-visibility case.

### Simulator Layer (`simulator/`)

- `base.py` — `VisibilitySimulator` ABC (Strategy pattern for swappable algorithms) and the whole-`SkyModel` strategy boundary: `Simulator.run()` builds one immutable `SkySolveRequest` (`Simulator.build_solve_request()`) and the selected strategy's `solve(request)` returns one `SkySolveOutcome`
- `rime.py` — `RIMESimulator`: direct RIME summation, O(N_src × N_bl × N_freq); `solve()` wraps the point/HEALPix/hybrid direct-sum path
- `mmode.py` — `MModeSimulator`: the m-mode full-sidereal harmonic forward model; `solve()` delegates to `core/mmode/solver.py::solve_mmode`
- `__init__.py` — the simulator registry; the accepted values of `execution.simulator` equal its keys (`rime`, `mmode`)

### Backends (`backends/`)

- `base.py` — Abstract `ArrayBackend` interface, including `stack`, `add`, `supports_compilation`, `compile`, and `synchronize(arr)`
- `numpy_backend.py` — CPU (always available); the reference every other backend is compared against
- `jax_backend.py` — JAX/XLA `ArrayBackend`; the standard gates use the CPU-only build; the isolated Linux `gpu` environment ran the one measured GPU (RTX 3090). The only backend with `supports_compilation is True`
- `dask_backend.py` — NumPy kernels on Dask arrays, always (the old `use_dask_arrays` flag, which nothing set, is gone); the chunking choice is required (`get_backend("dask", chunks=...)`) and named in `backend.name` (`dask-cpu[whole_array]`), and `matmul` never splits the 2×2 axes. Renamed from `numba_backend.py` because that class never compiled anything; `jit_compile` and `mode="gpu"` are gone
- Selection: `get_backend("auto" | "numpy" | "jax" | "dask")`; explicit discovery: `list_backends()` / `get_backend_info()`. `auto` deterministically selects NumPy without importing or probing JAX and never selects Dask. `get_backend("jax")` requires `device=` (`cpu`, `gpu`, `tpu` or `runtime_default`; a bare call raises `JAXDeviceRequiredError`), and `gpu` / `tpu` also `device_index=` (the JAX id); named JAX devices (`device=`, or `execution.jax.device` in a document) and the `gpu` / `tpu` aliases are strict and never fall back to CPU or to another index
- The `VisibilitySimulator.supports_gpu` default and `MModeSimulator.supports_gpu` are `False`; `RIMESimulator.supports_gpu` is `True`, for the one GPU measured end to end (RTX 3090, analytic beams); only such a measured run may support `True`. `get_backend("numba")` raises

### Benchmarks (`benchmarks/`)

- `record.py` — `BenchmarkRecord` (complete or `BenchmarkRecordError`; no partial record), plus `RetracingRecord` and `MemoryScalingRecord`
- `harness.py` — the timing discipline: setup vs steady state, compile time, `synchronize` before every clock stop, host transfer timed around `to_numpy` alone, `tracemalloc` peak in a separate untimed pass, correctness delta vs NumPy
- Run with `pixi run bench` (marked `performance` + `slow`, never gates). Output: `output/benchmarks/<UTC timestamp>-<host tag>.json`, gitignored

### I/O (`io/`)

- `config.py` — Pydantic v2 config models, top-level `RadioSimConfig`, loaded via `load_config()`
- `config_resolution.py` — resolves a loaded document plus `SimulationOverrides` into the frozen runtime inputs
- `instrument_config.py` — strict frozen instrument and baseline-selection inputs
- `beam_config.py` — strict typed loader for the `beams:` config section
- `instrument_sources.py` — strict loaders for local layouts, datasets, and known telescopes
- `hdf5.py` / `summary_json.py` / `standard_visibility.py` / `uvfits.py` — the result writers (HDF5, JSON summary, pyuvdata `UVData`, UVFITS). Each format's reader lives beside its writer (`load_result_hdf5`, `read_uvfits`, `read_measurement_set`); the JSON summary is write-only.
- `measurement_set.py` — CASA Measurement Set export (requires python-casacore)
- `atomic_paths.py` / `result_format.py` / `workflow_artifacts.py` — atomic publication paths, `ResultFormat` selection, and the staged run directory
- `jones_config.py` / `receptor_config.py` — strict typed loaders for the `jones:` and `receptors:` config sections
- `fits_utils.py` — FITS file utilities
- `noise_config.py` — strict typed loader for the `noise:` config section
- `yaml_loader.py` / `model_base.py` / `result_errors.py` — the one YAML loader, the strict config-model base, and typed result I/O failures

There is no `io/writers.py`; each writer is its own module in the list above.

### Utilities (`utils/`)

- `logging.py` — Logging configuration
- `network.py` / `vizier_host.py` — service reachability checks and the required VizieR host setting (there is no default host)
- `geodesy.py` / `coordinates.py` / `healpix.py` / `cosmology.py` / `device.py` — site-coordinate rules, RA/Dec and sidereal helpers, HEALPix sampling advice, 21 cm cosmology helpers, and host resource detection

### Visualization (`visualization/`)

- `bokeh_plots.py` — the result renderers behind `Simulator.plot()`; Bokeh is the only implemented result renderer (`workflow.plotting_backend: matplotlib` is refused)
- `sky/` — sky-model plots (point, HEALPix, harmonics, statistics)
- `observability/bokeh_renderer.py` — renders the plan from `core/observability/`

## The RIME Equation

`V_pq(ν, t) = Σ_s J_p(s, ν, t) · C_s(ν) · J_q^H(s, ν, t)`

**Critical**: The coherency matrix uses a 1/2 factor (`B = (1/2) × [[I+Q, U+iV], [U-iV, I-Q]]`, IAU Stokes V), so `Tr(B) = I` rather than `2I`. In the ideal matched unit-response case this gives `V_XX + V_YY = I` and `V_RR + V_LL = I`; arbitrary heterogeneous or non-unitary Jones chains need not preserve those sums. The canonical Jones chain order is `J_p = H_p G_p B_p Rc_p Kd_p X_p D_p C_p E_p P_p T_p Z_p` with K applied separately, leftmost nearest the correlator; `JonesChain` composes `terms[0] @ ... @ terms[-1]`, so terms are added in that same order. `P` sits **sky-side** of `C` (placing it receptor-side is wrong for a circular receptor), and `M`/`Q` are outside this product entirely. Q/U transport in both solvers uses the rotation part of the tangent map between frames, and every result declares `pol_convention == 'sum'`. Precision is fully controlled by PrecisionConfig — respect the user's chosen dtype everywhere, including coordinate conversions and phase calculations.

## Code Style

- **Formatter**: Ruff format (`pixi run format`; 88 char line length)
- **Linter**: Ruff (E, W, F, I, B, C4, UP rules; E501 ignored)
- **Type checker**: Pyright in strict mode, pinned `pyright ==1.1.408`, configured under `[tool.pyright]` in `pyproject.toml`. `pixi run typecheck` runs `python tools/check_pyright_baseline.py`, which fails only if the strict error total rises above the checked-in ceiling in `pyright-baseline.json`; `pixi run typecheck-report` prints the plain report and `pixi run typecheck-update` lowers the ceiling (it refuses to raise it). MyPy is not used anywhere in this repository
- **Commits**: Conventional format (`feat:`, `fix:`, `refactor:`, `test:`, `chore:`). Never include co-authored-by lines.

### Git workflow

After completing and verifying any small, coherent task that changes repository
files, create a local commit automatically before handing the work back. Do not
wait for a separate request to commit. Keep each commit narrowly scoped and use
the conventional message format above. Never push, create a pull request, or
otherwise publish commits without first asking the user and receiving explicit
approval.

## Configuration

YAML config is validated by the strict Pydantic `RadioSimConfig` model and resolved by `load_config()`. Its top-level sections are `instrument`, `beams`, `receptors`, `baseline_selection`, `sky_model`, `obs_time`, `obs_frequency`, `visibility`, `jones`, `noise`, `execution`, and `workflow`. The `instrument` section selects exactly one typed source and owns location and diameter precedence; `baseline_selection` owns the canonical correlation, length, and axial-azimuth filters; `receptors` owns the per-antenna receptor basis, the static `feed_rotation_deg`, and the single array-wide `output_basis` that names the reported correlation labels. The optional `jones` section carries one block per enabled term (`G`, `B`, `Rc`, `Kd`, `X`, `D`, `Z`, `T`, `M`, `Q`; `P` is not one of them, `jones: {P: ...}` is rejected, and P follows `receptors.frame` and the mount type); there is no `enabled: false` — delete the block instead — and a block resolving to the identity is rejected. See `configs/` for complete examples.

The pre-`v1.0` policy this file opens with is written down for contributors too, in `docs/contributing.rst` ("Pre-v1 API Evolution Policy"): refactors before `v1.0` move directly to the cleaner replacement rather than preserving backward compatibility, unless a deprecation path is explicitly requested, and every breaking change still lands in `docs/changelog.rst` or `docs/migration_guide.md`.
