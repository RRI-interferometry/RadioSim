<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/logo-dark.svg">
    <img alt="RadioSim logo" src="docs/_static/logo.svg" width="130">
  </picture>
</p>

# RadioSim

[![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://github.com/RRI-interferometry/RadioSim/actions/workflows/ci.yml/badge.svg)](https://github.com/RRI-interferometry/RadioSim/actions)

RadioSim simulates radio interferometer visibilities with the Radio
Interferometer Measurement Equation (RIME), with full polarization. You
describe the instrument, the sky, the beams and the observation in one strict
YAML file (or in Python), and RadioSim returns an immutable result with the
visibilities, their coordinates and a provenance record.

Version 0.5.0, beta. Interfaces can still change between releases; the
[migration guide](docs/migration_guide.md) lists every breaking change.

## Install

The distribution is named `pyradiosim`; the import name and the command stay
`radiosim`. It is not on PyPI yet: no release has been uploaded. The name
`radiosim` on PyPI and on Read the Docs belongs to a different project;
`pip install radiosim` installs that project, not this one.

Supported platforms are Linux x86-64 and macOS (Intel and Apple silicon).
Windows is not supported. Python 3.11 or 3.12.

The tested route is a clone with [Pixi](https://pixi.sh), which installs the
locked environment the tests run in:

```bash
git clone https://github.com/RRI-interferometry/RadioSim.git
cd RadioSim
pixi install
pixi run test
```

Without Pixi, pip can install from GitHub into a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install "git+https://github.com/RRI-interferometry/RadioSim.git"
```

This was checked on 2026-12-08 on macOS (Apple silicon) with Python 3.12, at
commit `0315ceb`: the `radiosim` command, `radiosim init`, `validate` and a
run worked, and the Python example below ran. It gives the NumPy backend only;
JAX, Dask and Measurement Set support are in the Pixi environment. The sample
files in `configs/` and `antenna_layout_examples/` are not installed by pip.

## First run

From the repository root, check the sample configuration and run it. Its sky
is synthetic `test_sources`, so it downloads nothing:

```bash
pixi run radiosim validate configs/config.yaml
pixi run radiosim --config configs/config.yaml
```

The run simulates 5 HERA antennas (15 baselines), 101 channels from 50 to
150 MHz and one hour of drift scan, and writes `visibilities.h5`, the resolved
configuration and a manifest into one directory under `output/`. The sample
sets `collision_policy: error`, so running it a second time fails while that
directory exists. Delete the directory, or set `collision_policy` to `suffix`
or `replace`, to run it again.

The same file from Python:

```python
from radiosim import Simulator

simulator = Simulator.from_yaml("configs/config.yaml")
result = simulator.run(progress=True)
print(result.visibilities.shape)  # time, baseline, frequency, correlation
assert result is simulator.result
```

`Simulator.from_yaml()` does not run the file's `workflow` section (saving,
plotting, logging); only the command line does. Save from Python with
`simulator.save(path, format=ResultFormat.HDF5)`
(`from radiosim.io.result_format import ResultFormat`).

A small run built in Python, without a YAML file:

```python
from radiosim import Simulator
from radiosim.io.config import ExecutionConfig, PrecisionInput
from radiosim.io.instrument_config import (
    BaselineSelectionConfig,
    InstrumentConfig,
    InstrumentLocationConfig,
    LayoutFileSourceConfig,
)

instrument = InstrumentConfig(
    source=LayoutFileSourceConfig(
        path="antenna_layout_examples/hera_5.txt",
        format="radiosim",
        telescope_name="HERA",
    ),
    location=InstrumentLocationConfig(
        longitude_deg=21.4283,
        latitude_deg=-30.72152,
        height_m=1051.69,
    ),
    default_diameter_m=14.0,
)

simulator = Simulator.from_parameters(
    instrument=instrument,
    baseline_selection=BaselineSelectionConfig(correlations="all"),
    channel_frequencies_hz=(100_000_000.0, 101_500_000.0, 108_000_000.0),
    channel_widths_hz=(1_000_000.0, 1_000_000.0, 1_000_000.0),
    start_time="2025-01-01T00:00:00",
    duration_seconds=1.0,
    time_step_seconds=1.0,
    exposure_rule="full_cadence",
    sky_model={"sources": [{"kind": "test_sources", "num_sources": 3}]},
    execution=ExecutionConfig(
        backend="numpy",
        precision=PrecisionInput(preset="double"),
        offline=True,
    ),
)
result = simulator.run(progress=False)
print(result.visibilities.shape)  # (1, 15, 3, 4)
print(result.stokes_i().shape)    # (1, 15, 3)
```

The visibility axes are `(time, baseline, frequency, correlation)`. The
correlation labels follow the output basis: `XX, XY, YX, YY` for linear feeds
(the default) and `RR, RL, LR, LL` for circular. Read `result.correlations`
rather than assuming the linear labels.

### A complete YAML file

This is the whole schema for a small run. Relative paths are read from the
YAML file's folder, so save it in `configs/` to run it as written. Unknown
fields are rejected.

```yaml
instrument:
  source:
    kind: layout_file
    path: ../antenna_layout_examples/hera_5.txt
    format: radiosim
    telescope_name: HERA
  location:
    longitude_deg: 21.4283
    latitude_deg: -30.72152
    height_m: 1051.69
  default_diameter_m: 14.0
  diameter_overrides: []

baseline_selection:
  correlations: all
  length_filter: null
  azimuth_ranges_deg: []

obs_time:
  start_time: "2025-01-01T00:00:00"
  duration_seconds: 1.0
  time_step_seconds: 1.0
  exposure_rule: full_cadence

obs_frequency:
  mode: explicit
  channel_frequencies_hz: [100000000.0, 101500000.0, 108000000.0]
  channel_widths_hz: [1000000.0, 1000000.0, 1000000.0]

sky_model:
  sources:
    - kind: test_sources
      num_sources: 3

beams:
  mode: analytic
  model:
    kind: circular_aperture
    taper:
      kind: gaussian
      edge_taper_db: 10.0

execution:
  backend: numpy
  precision:
    preset: double
  simulator: rime
  offline: true

workflow:
  output_dir: output
  result_filename: visibilities
  result_format: hdf5
  collision_policy: error
  save_results: false
  plot_results: false
  open_plots_in_browser: false
  plotting_backend: bokeh
  visibility_phase_unit: radians
  save_log: false
```

`pixi run radiosim init` writes a starter configuration and the antenna layout
it names. The [configuration guide](docs/user_guide/configuration.rst) covers
every section.

## What it supports

- **Solvers** (`execution.simulator`): `rime`, a direct sum over sources,
  baselines, times and channels; and `mmode`, a full-sidereal-day m-mode
  forward model with a convergence check that refuses a run whose harmonic
  sum has not converged.
- **Sky**: point sources (with optional Gaussian shapes and polarization),
  HEALPix maps, or both summed (`hybrid`, `rime` only). Loaders:
  - catalogues from VizieR: `gleam`, `mals`, `lotss`, `vlssr`, `tgss`,
    `wenss`, `sumss`, `nvss`, `3c`, `vlass`; and `racs` from CASDA (these
    need network access);
  - diffuse maps: `diffuse_sky` (`gsm`, `gsm2008`, `gsm2016`, `lfsm`,
    `haslam`), `pysm3`, `realistic_foreground`;
  - files: `bbs`, `fits_image`, `pyradiosky_file`, `skyh5_multifile`;
  - synthetic: `test_sources`, `poisson_confusion`,
    `extragalactic_point_sources`.
- **Instrument**: an antenna layout file, a dataset, or a known telescope;
  per-antenna dish diameters; baseline selection by correlation, length and
  azimuth.
- **Beams**: analytic aperture beams (circular, rectangular, elliptical, with
  illumination tapers), traced offset dual reflectors (conic or shaped), FITS
  beams through pyuvdata, per antenna or shared,
  and full-efield beams (`short_dipole` and FITS).
- **Receptors**: linear or circular feed pairs with a static feed rotation,
  general feed pairs (two ellipses, not necessarily orthogonal) and
  single-feed antennas, either of the last two optionally tabulated against
  frequency; results in one array-wide basis. UVData, UVFITS and Measurement
  Set exports and `mmode` refuse general pairs, single feeds and tabulated
  feeds.
- **Jones terms**: the geometric phase (K), the primary beam (E) and the
  receptor terms (C, H) always apply. For scalar beams the receptor-frame
  rotation (P) comes from `receptors.frame` and the antenna mount type, not
  from `jones:`; under `celestial` it is the identity. An
  optional `jones:` section adds gains (G), bandpass (B), cable reflection
  (Rc), instrumental delay (Kd), cross-hand phase and delay (X), polarization
  leakage (D), troposphere (T), ionosphere (Z), and two per-baseline effects, closure
  error (M) and time and bandwidth smearing (Q). See the
  [Jones guide](docs/user_guide/jones_matrices.rst).
- **Backends** (`execution.backend`): `numpy` (default), `jax` and `dask`.
  Dask gives results identical to NumPy and JAX on CPU agrees with NumPy to a
  relative 1e-12. JAX needs `execution.jax.device` (`cpu`, `gpu`, `tpu` or
  `runtime_default`; `--jax-device` on the command line), and the result names
  the device it ran on.
- **Output**: HDF5 (complete, can be read back), a summary JSON (metadata
  only), CASA Measurement Set (needs python-casacore) and UVFITS. Plots with
  `Simulator.plot()` and an observability planner with
  `Simulator.plot_observability()`.
- **Command line**: `radiosim --config FILE`, and the subcommands
  `validate`, `init`, `simulate` and `status`.

## Limits

Read these before using RadioSim for science.

- Beta software. Interfaces and results can still change between releases.
- The phase centre is the zenith (drift scan) unless
  `visibility.phase_center` tracks a fixed RA/Dec (`icrs` or `fk5`), which
  only `rime` supports. The beam still points where the mount points: a
  tracked phase centre is not a tracking telescope.
- Thermal noise is added only when the config has a `noise:` section, whose
  `model` is required: `independent` per correlation, `baseline_covariance`
  (the four products of one baseline correlated, strong-source term
  included) or `array_covariance` (every two products of the array).
- It is not fast. The time and frequency loops run in Python. JAX on a CPU,
  with four CPU threads against NumPy on one, was faster than NumPy on larger
  problems and slower on small ones, more of them when JAX has one thread; see
  "JAX on a CPU" in the [backend guide](docs/user_guide/backends.rst). On the one GPU measured
  (RTX 3090), larger problems ran faster than NumPy and small ones slower. Run `pixi run bench` to measure your own machine.
- `mmode` refuses any Jones term that changes with time. A static turbulent
  ionospheric screen runs, but its fluctuation is integrated source by source and
  is slow. Sources that rise and set are accurate to several per
  cent at a small `lmax`, and a source whose track runs beside the horizon keeps
  almost half of its largest visibility unresolved there: the truncation gate
  refuses such a run under any `deficit_tolerance` below that, and publishes it,
  with the bound recorded, under `recorded_only`. A full-sky HEALPix map
  is better served by `rime`. A polarized `mmode` run must name `receptors.frame`. Use
  `rime` for these inputs.
- Not supported: antennas with more than two feeds, a feed rotation that
  changes with time, and power, HEALPix, orthoslant, phased-array and
  three-component BeamFITS files.

The [configuration support page](docs/user_guide/configuration_support.rst)
and the [backend guide](docs/user_guide/backends.rst) give the details.

## Documentation

The documentation is in `docs/` and builds with `make -C docs html` (Sphinx
runs through Pixi). It will be hosted at <https://pyradiosim.readthedocs.io/>.
Start with:

- [Installation](docs/installation.rst) and [quick start](docs/quickstart.rst)
- [Configuration guide](docs/user_guide/configuration.rst)
- [Guide for AI agents using RadioSim](docs/agent_guide.rst)
- [Migration guide](docs/migration_guide.md) and [changelog](docs/changelog.rst)
- [Example script](examples/scripts/simple_simulation.py) and
  [notebook](examples/notebooks/01_basic_usage.ipynb)
- Sample configurations in [`configs/`](configs/):
  [`config.yaml`](configs/config.yaml) (synthetic sky, no downloads),
  [`hybrid_sky_example.yaml`](configs/hybrid_sky_example.yaml),
  [`realistic_foreground_example.yaml`](configs/realistic_foreground_example.yaml)
  (needs network access) and
  [`receptor_circular_example.yaml`](configs/receptor_circular_example.yaml)

## Development

```bash
pixi run test          # the test suite, in parallel
pixi run doctest       # docstring examples
pixi run lint
pixi run check-format
pixi run bench         # backend benchmarks, never gating
```

Developer rules are in [`AGENTS.md`](AGENTS.md) and
[`docs/contributing.rst`](docs/contributing.rst). The `simulators/` folder
holds 41 other simulators as git submodules, for reference reading only. They
are not part of the package and a plain clone does not fetch them.

## Citing RadioSim

If you use RadioSim, cite the version you used. The citation metadata are in
[`CITATION.cff`](CITATION.cff); GitHub's "Cite this repository" button gives
them as APA and BibTeX. There is no paper yet.

## Contact

Report bugs and ask questions in
[GitHub issues](https://github.com/RRI-interferometry/RadioSim/issues).

## License

MIT. See [LICENSE](LICENSE).
