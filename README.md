# FBD-based Self-Seeding for GENESIS

Simulation pipeline for hard X-ray self-seeding (HXRSS) FEL studies, coupling **GENESIS4** undulator simulations with a **Forward Bragg Diffraction (FBD)** crystal-monochromator filter implemented in Python.

## Background

**Self-seeding** is a two-stage FEL scheme: a first undulator section produces SASE radiation from the electron beam, that radiation is spectrally filtered (monochromatized) by a crystal, and the electron beam — delayed through a magnetic chicane so it overlaps the filtered pulse in time — is sent through a second undulator section where it amplifies the now-narrow-bandwidth seed. This produces radiation with much better longitudinal coherence (narrower bandwidth, closer to Fourier-transform limit) than pure SASE.

**FBD (Forward Bragg Diffraction)** is the transmission-geometry variant of the crystal monochromator used for hard X-ray self-seeding: the SASE pulse passes through a thin crystal in the forward (Bragg-transmission) direction, which imposes a narrow-band spectral (and, for off-axis/angular content, spatial) response on the field via the crystal's dynamical-diffraction susceptibility. This repository computes that crystal response with [`crystalpy`](https://github.com/oasys-kit/crystalpy)/`xraylib` and applies it directly to the complex GENESIS radiation field in the frequency domain (1D, on-axis) or in `(kx, frequency)` space (2D, angle-resolved), instead of running a full ray-tracing/wave-optics beamline code for the crystal.

## Workflow overview

Each of the two top-level scenarios below runs the same three (or four) stage pipeline; they differ only in how the electron beam entering the first undulator is defined.

```
 [1st_UND_section]  --field dump-->  [FBD_filtering]  --filtered field-->  [2nd_UND_section]
   GENESIS4 (SASE)        .fld.h5      crystalpy / FBD filter    .h5           GENESIS4 (seeded)
        |                                                                          ^
        `-------------------------- particle dump (.par.h5) -----------------------'
```

1. **1st_UND_section** — GENESIS4 runs the electron beam through the first undulator line to generate SASE radiation and dumps the radiation field (`*.fld.h5`) and the particle distribution (`*.par.h5`) at a marker element (`dumpfield=1, dumpbeam=1` in the `.lat` file).
   - Run with `genesis.sh` (single shot) → `genesis4 <rootname>.in`.
   - `make_shots.sh` clones `shot_1` into `shot_2 … shot_N` for a shot-noise ensemble (each shot gets a different `seed` in the `.in` file), and `run_all_shots_sequential*.pbs` submits the whole ensemble sequentially on a PBS cluster.

2. **FBD_filtering** — `run_fbd_filtering.py` loads the field dump from step 1 (`INPUT_H5`), applies the FBD crystal filter, optionally applies the chicane time-delay shift (read from the `.lat` file), and writes the filtered seed field to `genesis_fbd_filtered.fld.h5`.
   - Driven by `fbd_filtering.sh` (single-process; MPI is refused for this step).
   - The filtering logic lives in the local `fbd_modular` package (see below).
   - `FILTER_MODE = "kspace"` requires a precomputed 2D crystal-response LUT, built once via `scripts/build_crystalpy_2d_lut.py` / `.sh` (this step *does* use MPI).
   - `FBD_filtering_make_shots_fixed_v2.sh` clones `shot_1` into a per-shot ensemble and rewrites each shot's `INPUT_H5` / `CHICANE_LATTICE_PATH` to point at the matching `1st_UND_section/shot_i` outputs.

3. **2nd_UND_section** (`2nd_UND_section_20MeV` in the built-in-beam scenario) — GENESIS4 imports the FBD-filtered field as the seed (`&importfield`) and the electron beam dumped from step 1 (`&importbeam`), and tracks the seeded amplification through the second undulator line. Run the same way as step 1 (`genesis.sh`, `make_shots_2nd_UND_section.sh`, `run_all_shots_sequential_2nd_UND_section.pbs`).

4. **pulse_propagation_before_filtering / pulse_propagation_after_filtering** (ELEGANT scenario only) — auxiliary GENESIS4 runs that propagate the radiation field alone (a short, low-current pseudo-beam, no real gain) through the chicane drift, once with the unfiltered field and once with the FBD-filtered field. These are diagnostic runs to inspect how the pulse evolves in the chicane independent of second-undulator gain, and the "after filtering" output field is what the 2nd_UND_section `&importfield` actually points at in that scenario.

Post-processing/plotting scripts (`spectrum_analysis*.py`, `gain_curve*.py`, `pngs/*.py`, etc., described below) are run manually after the corresponding GENESIS stage/ensemble has finished.

## Repository structure

```
.
├── 2_stage_FBD_self-seeding_with_GENESIS_built_in_beam/   # Scenario A: electron beam generated internally by GENESIS4
│   ├── 1st_UND_section/
│   │   ├── shot_1/
│   │   │   ├── built_in_10keV.in         # GENESIS4 namelist input (beam profile via &profile_step/&profile_polynom)
│   │   │   ├── built_in_10keV.lat        # Undulator/FODO/chicane lattice
│   │   │   ├── genesis.sh                # PBS job: single GENESIS4 run
│   │   │   └── pngs/                     # Per-shot diagnostic plot scripts + output PNGs
│   │   ├── make_shots.sh                 # Clone shot_1 -> shot_2..shot_N, randomize seed
│   │   ├── run_all_shots_sequential.pbs  # Submit the full shot ensemble sequentially
│   │   ├── gain_curve_former.py, gain-stability.py, spectrum_analysis*.py   # Ensemble-level analysis
│   │   └── plot_fluctuation_vs_z_at_width.py
│   ├── FBD_filtering/
│   │   └── shot_1/
│   │       ├── run_fbd_filtering.py      # Main FBD filtering driver (edit INPUT_H5/OUTPUT_H5/FILTER_MODE here)
│   │       ├── fbd_filtering.sh          # PBS job: single-process filtering run
│   │       ├── fbd_modular/              # FBD filter implementation (see table below)
│   │       ├── scripts/                  # Crystal LUT builder + diagnostics + PAL beamline geometry
│   │       └── PATCH_NOTES.md            # Changelog of the fbd_modular package
│   │   ├── FBD_filtering_make_shots_fixed_v2.sh
│   │   └── FBD_filtering_run_all_shots_sequential_fixed_v2.pbs
│   └── 2nd_UND_section_20MeV/
│       ├── shot_1/                       # &importfield + &importbeam GENESIS4 run
│       ├── make_shots_2nd_UND_section.sh
│       ├── run_all_shots_sequential_2nd_UND_section.pbs
│       └── spectrum_analysis*.py, current_power_profile*.py, gain_curve_latter_time_regions_individual_shots.py
│
├── 2_stage_FBD_self-seeding_with_ELEGANT_generated_beam/  # Scenario B: electron beam imported from an external ELEGANT simulation
│   ├── 1st_UND_section/                  # Same as above, but &importdistribution loads ebeam_data_from_ELEGANT.out.h5
│   ├── FBD_filtering/                    # Same fbd_modular pipeline as Scenario A
│   ├── pulse_propagation_before_filtering/   # Field-only propagation through the chicane, pre-FBD field
│   ├── pulse_propagation_after_filtering/    # Field-only propagation through the chicane, FBD-filtered field
│   └── 2nd_UND_section/                  # Seeded second-undulator run
│
└── .gitignore
```

### `fbd_modular/` package (the FBD filter core)

| File | Purpose |
|---|---|
| `config.py` | `CrystalConfig`, `KSpaceFilterConfig`, `ChicaneShiftConfig`, `RuntimeConfig` dataclasses used to parametrize a run. |
| `genesis_io.py` | Reads/writes GENESIS4 field HDF5 files (`load_genesis4_field`, `save_filtered_field_h5`). |
| `crystal_lut.py` | Builds the 1D (frequency-only) crystal transmission look-up table from `crystalpy`/`xraylib` (Bragg angle, Darwin width, complex transmission vs. frequency). |
| `filter_1d.py` | Applies the on-axis (1D, frequency-only) FBD filter to each transverse pixel — `fbd_filtering_chunk`. |
| `filter_kspace_fftw_numba.py` | Angle-resolved (2D, `kx`–frequency) FBD filter using an FFTW/numba-accelerated pipeline and a precomputed 2D pitch-angle LUT — `fbd_filtering_chunk_kspace`. |
| `scripts/build_crystalpy_2d_lut.py` (+ `.sh`) | MPI-parallel generation of the 2D `(kx, frequency)` crystal-response LUT consumed by `filter_kspace_fftw_numba.py`. |
| `padding.py` | Zero-pads/crops the time axis (`N_TIMES` factor) before/after FFT-based filtering to avoid wraparound artifacts. |
| `chicane_delay.py` | Parses the chicane `delay` (in meters) from a `.lat` file and applies the corresponding sub-slice, zero-filled time shift to the filtered field, memory-bounded via `FBD_SHIFT_WORK_MB`. |
| `utils.py` | Timestamps and process memory (current/peak RSS) reporting used in the driver's log output. |
| `scripts/pal_geometry.py`, `scripts/fbd_parameters_from_crystalpy.py` | PAL-XFEL-specific beamline geometry helpers and crystal-parameter derivation used when preparing a new filter configuration. |
| `scripts/diagnose_fbd_filtering.py`, `scripts/2d_projected_images_modified.py` | Standalone diagnostics for a completed filtering run. |

### Diagnostics / plotting scripts

Each `shot_N/pngs/` directory contains small, self-contained scripts (`2d_projected_images.py`, `bunching_waterfall.py`, `spectra/spectra.py` or `spectra_2eV/power_and_spectra.py`, `GENESIS_sim_check_1.py`/`_2.py`, `beam_energy_dist/beam_energy_dist.py`, `count_spike_with_spacing.py`) that read a single shot's GENESIS4 output and save PNG plots (power/bunching waterfalls, far-field spectra, beam energy/size profiles). The section-level scripts (`spectrum_analysis*.py`, `gain_curve*.py`, `current_power_profile*.py`, `plot_fluctuation_vs_z_at_width.py`) aggregate statistics (peak/SNR/jitter, gain curves, power fluctuation) across the full shot ensemble of a section.

## Environment

- **GENESIS4** — the exact version used to generate these inputs is not recorded in the repo. TODO: pin the GENESIS4 version/commit.
- **Python** — compiled `__pycache__` artifacts indicate the FBD scripts were run under **CPython 3.11**; no lower bound is otherwise enforced. TODO: confirm the minimum supported version.
- **MPI** — an MPI implementation with `mpirun` (used for GENESIS4 runs and for `scripts/build_crystalpy_2d_lut.py`); `mpi4py` for the Python side.
- **Python packages** (inferred from imports; no `requirements.txt`/`environment.yml` is checked in yet — TODO: add one):
  - `numpy`, `scipy`
  - `h5py` (GENESIS4 HDF5 field/particle I/O)
  - `numba`, `pyfftw` (accelerated k-space FBD filter)
  - `mpi4py` (2D LUT generation only)
  - `matplotlib` (all plotting scripts)
  - `psutil` (memory reporting; falls back gracefully if `memory_profiler` is missing)
  - [`crystalpy`](https://github.com/oasys-kit/crystalpy) and `xraylib` (crystal dynamical-diffraction calculations)
- **Scheduler** — job scripts (`*.sh`, `*.pbs`) target a PBS/Torque cluster (`#PBS` directives, `$PBS_NODEFILE`). TODO: add a non-PBS/local run path for users without PBS.

> **Note:** All `.sh`/`.pbs` scripts and `run_fbd_filtering.py`/`fbd_modular` configs currently hard-code absolute paths from the original PAL-XFEL cluster environment (e.g. `/home4/pal/kmoon/...`, `/home4/pal/kmoon/anaconda3/envs/genesis4/bin/genesis4`). These must be edited (interpreter path, `BASE_DIR`, `INPUT_H5`, `CHICANE_LATTICE_PATH`, etc.) before running on another machine. TODO: parametrize via environment variables or a config file.

## How to run

Paths below assume the PBS cluster paths have already been adapted to your environment.

**1. Run the first undulator section (single shot):**
```bash
cd 2_stage_FBD_self-seeding_with_GENESIS_built_in_beam/1st_UND_section/shot_1
qsub genesis.sh          # or: mpirun -n <N> genesis4 built_in_10keV.in > genesis.log
```

**2. Build a multi-shot ensemble and submit it:**
```bash
cd 2_stage_FBD_self-seeding_with_GENESIS_built_in_beam/1st_UND_section
./make_shots.sh                          # clones shot_1 -> shot_2..shot_N with unique seeds
qsub run_all_shots_sequential.pbs        # runs shot_1..shot_N sequentially
```

**3. FBD-filter the resulting field (single shot):**
```bash
cd 2_stage_FBD_self-seeding_with_GENESIS_built_in_beam/FBD_filtering/shot_1
# edit INPUT_H5 / OUTPUT_H5 / FILTER_MODE / crystal parameters in run_fbd_filtering.py
qsub fbd_filtering.sh                    # or: python run_fbd_filtering.py
```
For `FILTER_MODE = "kspace"`, first build the 2D crystal LUT once:
```bash
cd 2_stage_FBD_self-seeding_with_GENESIS_built_in_beam/FBD_filtering/shot_1/scripts
qsub build_crystalpy_2d_lut.sh           # or: mpirun -n <N> python build_crystalpy_2d_lut.py
```
To replicate the filtering step across the whole shot ensemble:
```bash
cd 2_stage_FBD_self-seeding_with_GENESIS_built_in_beam/FBD_filtering
N_SHOTS=30 ./FBD_filtering_make_shots_fixed_v2.sh
qsub FBD_filtering_run_all_shots_sequential_fixed_v2.pbs
```

**4. Run the seeded second undulator section:**
```bash
cd 2_stage_FBD_self-seeding_with_GENESIS_built_in_beam/2nd_UND_section_20MeV/shot_1
# HH_10keV.in / built_in_10keV.in already points &importfield / &importbeam at the
# outputs from steps 1 and 3 above — update the paths if you changed BASE_DIR.
qsub genesis.sh
```
Or as an ensemble, analogous to step 2, using `make_shots_2nd_UND_section.sh` and `run_all_shots_sequential_2nd_UND_section.pbs`.

**5. Post-process / plot:**
```bash
cd 2_stage_FBD_self-seeding_with_GENESIS_built_in_beam/2nd_UND_section_20MeV/shot_1/pngs
python power_and_spectra.py              # per-shot plots
cd ..
python spectrum_analysis_2nd_UND_exit.py # ensemble-level plots
```

The `2_stage_FBD_self-seeding_with_ELEGANT_generated_beam` scenario follows the same commands one directory tree over, with the extra `pulse_propagation_before_filtering` / `pulse_propagation_after_filtering` runs executed between steps 3 and 4.

## Input file formats and outputs

- **`*.in`** — GENESIS4 main input namelist (`&setup`, `&lattice`, `&time`, `&field`, `&profile_step`/`&profile_polynom` or `&importdistribution`, `&importfield`, `&importbeam`, `&wake`, `&write`, `&track`). Selects the lattice file, beam definition (built-in analytic profile, or an imported ELEGANT/GENESIS distribution), and, for the second-stage run, the seed field and beam files produced by the earlier stages.
- **`*.lat`** — GENESIS4 lattice file: `DRIFT`/`QUADRUPOLE`/`UNDULATOR`/`CHICANE`/`MARKER` element definitions and the `LINE` beamlines; the `CHICANE` element's `delay` (m) is what `chicane_delay.py` reads for the FBD time-shift correction.
- **`*.fld.h5`** — GENESIS4 radiation field dump (complex field per slice/transverse grid point), read/written via `fbd_modular/genesis_io.py`. This is the FBD filter's input and output format (`genesis_fbd_filtered.fld.h5`).
- **`*.par.h5`** — GENESIS4 particle (macroparticle) dump, imported into the second undulator run via `&importbeam`.
- **`ebeam_data_from_ELEGANT.out.h5`** (ELEGANT scenario, `&importdistribution`) — an electron-beam phase-space distribution produced by an external ELEGANT simulation. **Not included in this repository** — TODO: document/provide the ELEGANT lattice or script that generates it.
- **`*.npz`** — cached crystal-response LUTs (`crystalpy_2d_complex_lut_pitch_sigma.npz` etc.) produced by `scripts/build_crystalpy_2d_lut.py`.
- **`genesis.log`, `fbd_filtering.log`, `build_crystalpy_2d_lut.log`** — run logs from the corresponding driver script.
- **`pngs/*.png`, section-level `*.png`** — diagnostic plots (power/bunching waterfalls, far-field spectra and phase, beam energy/size profiles, gain curves, spectral peak/SNR/jitter statistics across shot ensembles).

Large binary results (`*.h5`, `*.npy`, `*.npz`, GENESIS4 numeric slice dumps, etc.) are excluded from version control via `.gitignore` — only input files, scripts, and small representative plots are tracked.

## Citation

TODO: no publication or dataset DOI is currently associated with this repository. If you use this code, please cite the associated paper here once available (e.g. via a `CITATION.cff` file), and cite [GENESIS4](https://github.com/svenreiche/Genesis-1.3-Version4) and [crystalpy](https://github.com/oasys-kit/crystalpy) per their own citation guidance.

## License

TODO: no `LICENSE` file is currently included in this repository. Add one (e.g. MIT/BSD/GPL) before treating this repository as open for reuse.
