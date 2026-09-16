# FBD-based Self-Seeding for GENESIS

Two-stage hard X-ray self-seeding (HXRSS) simulations for a PAL-XFEL-like undulator line,
combining **GENESIS 1.3 Version 4** FEL tracking with a **Forward Bragg Diffraction (FBD)**
crystal filter applied directly to the GENESIS radiation field.

The first undulator section generates SASE radiation and dumps the complex field. A Python
package (`fbd_modular`) multiplies that field by the complex transmission amplitude of a thin
diamond crystal in Bragg-transmission geometry — computed with
[`crystalpy`](https://github.com/oasys-kit/crystalpy) + `xraylib` — and writes the result back as a
GENESIS field file. The second undulator section imports the filtered field as a seed together with
the electron beam dumped after the chicane, and amplifies it.

Everything here is run at 10 keV photon energy (`lambda0 = 1.2398419843e-10 m`) on a
PBS/Torque cluster.

---

## Table of contents

- [Physics and pipeline](#physics-and-pipeline)
- [Repository structure](#repository-structure)
- [The `fbd_modular` package](#the-fbd_modular-package)
- [Requirements](#requirements)
- [Execution environment](#execution-environment)
- [How to run](#how-to-run)
- [Configuration reference](#configuration-reference)
- [File formats](#file-formats)
- [Analysis and plotting scripts](#analysis-and-plotting-scripts)
- [License](#license)
- [Citation](#citation)
- [TODO](#todo)

---

## Physics and pipeline

FBD (forward Bragg diffraction, i.e. Bragg-**transmission** geometry) is the standard hard X-ray
self-seeding monochromator scheme: the SASE pulse passes *through* a thin crystal, and the crystal's
dynamical-diffraction response leaves a narrow-band, long-lasting "wake" behind the transmitted
pulse. That wake is the monochromatic seed. The electron beam is delayed by a magnetic chicane so
that it overlaps the wake in time in the second undulator section.

In this repository the crystal is not ray-traced. Instead the complex on-axis transmission amplitude
`T_sigma(omega)` (`crystalpy`'s `Diffraction.calculateDiffractedComplexAmplitudes` with
`BraggTransmission` geometry, `DiffractionSetupXraylib`) is tabulated once and applied as a
multiplicative filter in the frequency domain:

```
E_out(f, x, y) = T(f [, kx]) * E_in(f, x, y)
```

Two filter modes are implemented:

| `FILTER_MODE` | Module | Response | Notes |
|---|---|---|---|
| `"1d"` | `fbd_modular/filter_1d.py` | `T(f)` — on-axis only, identical for every transverse pixel | LUT built on the fly from `crystalpy`, cached in-process |
| `"kspace"` | `fbd_modular/filter_kspace_fftw_numba.py` | `T(f, kx)` — angle-resolved, pitch angle `theta = kx / k0` | Needs a precomputed 2D `.npz` LUT; PAL-XFEL convention uses the x–z plane only (KX only). Uses `pyfftw` + `numba` when available, falls back to `scipy.fft` |

Both modes zero-pad the time axis by `N_TIMES` (even, `>= 2`; `N_TIMES/2` blocks before the pulse and
`N_TIMES/2 - 1` after) so the FBD wake is not wrapped around the GENESIS time window, and crop back to
the original slice count after the inverse FFT.

### Stage flow

**Scenario A — `2_stage_FBD_self-seeding_with_GENESIS_built_in_beam/`**
(electron beam defined analytically inside GENESIS via `&profile_step` / `&profile_polynom`)

```
1st_UND_section            FBD_filtering                2nd_UND_section_20MeV
  FODO1..FODO4       -->     run_fbd_filtering.py   -->   &importfield  <- genesis_fbd_filtered.fld.h5
  + CHICANE C                (FILTER_MODE = "1d")         &importbeam   <- *.1561.par.h5
  + MARKER M                                              FODO5..FODO10 + UND21
  dumpfield=1, dumpbeam=1
```

The chicane `C` (`delay = 1.0669763176656542e-05 m`, i.e. `delay/c ~ 35.6 fs`) sits **before** the
marker `M`, so GENESIS itself has already applied the relative field/beam slippage by the time the
field is dumped. Accordingly `APPLY_CHICANE_DELAY_SHIFT = False` in this scenario's
`run_fbd_filtering.py`.

**Scenario B — `2_stage_FBD_self-seeding_with_ELEGANT_generated_beam/`**
(electron beam imported from an external ELEGANT run via `&importdistribution`,
`charge = 191.5 pC`, head-horn current profile, tapered undulators)

```
1st_UND_section  -->  pulse_propagation_   -->  FBD_filtering  -->  pulse_propagation_  -->  2nd_UND_section
  FORMER, MF, C, MB     before_filtering          (chicane delay        after_filtering       &importfield
  MF: dumpfield=1       DR3 = 2.16 m drift         shift applied         DR3 = 2.16 m drift   &importbeam
  MB: dumpbeam=1        field-only run             in software)          field-only run
```

Here the field marker `MF` is placed **before** the chicane `C` and the beam marker `MB` after it, so
the field-side delay is *not* applied by GENESIS. Instead `run_fbd_filtering.py` runs with
`APPLY_CHICANE_DELAY_SHIFT = True`: `fbd_modular/chicane_delay.py` parses `delay` (meters) out of the
lattice file, converts it to `delay/c`, and shifts the filtered field along the slice axis (with
linear interpolation for fractional slices, zero fill — never a circular wrap) *inside* the padded
window, before cropping. The two `pulse_propagation_*` runs are zero-current GENESIS runs
(`&profile_step` with `c0 = 0`) that propagate the field alone through `2.16 m = l_chicane/2` of drift
before and after the crystal, so that the seed reaching the second section has the correct diffraction
history.

---

## Repository structure

```
.
├── 2_stage_FBD_self-seeding_with_GENESIS_built_in_beam/
│   ├── 1st_UND_section/
│   │   ├── make_shots.sh                      # clone shot_1 -> shot_2..30, set seed = shot number
│   │   ├── run_all_shots_sequential.pbs       # run shot_1..60 sequentially under one PBS job
│   │   ├── gain_curve_former.py
│   │   ├── gain-stability.py
│   │   ├── plot_fluctuation_vs_z_at_width.py
│   │   ├── spectrum_analysis.py
│   │   ├── spectrum_analysis_2nd_UND_exit.py
│   │   ├── spectrum_analysis_filtering_efficiency.py
│   │   ├── spectrum_analysis_varying_filtering_width.py
│   │   └── shot_1/
│   │       ├── built_in_10keV.in              # &setup/&time/&field/&profile_*/&beam/&track
│   │       ├── built_in_10keV.lat             # FODO1..4 + CHICANE C + MARKER M
│   │       ├── genesis.sh                     # PBS: mpirun genesis4
│   │       ├── genesis.log
│   │       └── pngs/
│   │           ├── 2d_projected_images.py
│   │           ├── bunching_waterfall.py
│   │           ├── count_spike_with_spacing.py
│   │           ├── GENESIS_sim_check_1.py     # lattice plot
│   │           ├── GENESIS_sim_check_2.py     # current/energy/beam-size profiles
│   │           ├── beam_energy_dist/beam_energy_dist.py
│   │           ├── spectra/spectra.py
│   │           └── *.png
│   ├── FBD_filtering/
│   │   ├── FBD_filtering_make_shots_fixed_v2.sh          # clone shots, rewrite INPUT_H5 / CHICANE_LATTICE_PATH
│   │   ├── FBD_filtering_run_all_shots_sequential_fixed_v2.pbs
│   │   └── shot_1/
│   │       ├── run_fbd_filtering.py           # the driver: all user settings live at the top
│   │       ├── fbd_filtering.sh               # PBS: single-process python
│   │       ├── fbd_filtering.log
│   │       ├── PATCH_NOTES.md                 # changelog of fbd_modular (padding, MPI, LUT metadata,
│   │       │                                  #   chicane shift, memory fixes, peak-RSS reporting)
│   │       ├── fbd_modular/
│   │       │   ├── __init__.py
│   │       │   ├── config.py
│   │       │   ├── genesis_io.py
│   │       │   ├── crystal_lut.py
│   │       │   ├── filter_1d.py
│   │       │   ├── filter_kspace_fftw_numba.py
│   │       │   ├── padding.py
│   │       │   ├── chicane_delay.py
│   │       │   └── utils.py
│   │       └── scripts/
│   │           ├── build_crystalpy_2d_lut.py  # MPI 2D (energy x pitch) LUT generator
│   │           ├── build_crystalpy_2d_lut.sh  # PBS wrapper for the above
│   │           ├── pal_geometry.py            # PAL-XFEL CrystalGUI pitch/roll/yaw geometry
│   │           ├── fbd_parameters_from_crystalpy.py
│   │           ├── diagnose_fbd_filtering.py  # spectra / time profiles of a finished filtering run
│   │           ├── 2d_projected_images_modified.py
│   │           ├── diagnostics_fbd/           # (output dir, emptied by the make_shots script)
│   │           └── *.png
│   └── 2nd_UND_section_20MeV/
│       ├── make_shots_2nd_UND_section.sh      # clone shots; point &importfield/&importbeam at shot_i
│       ├── run_all_shots_sequential_2nd_UND_section.pbs
│       ├── current_power_profile_Nz0_100shots_node_jitter.py
│       ├── gain_curve_latter_time_regions_individual_shots.py
│       ├── spectrum_analysis_2nd_UND_entr.py
│       ├── spectrum_analysis_2nd_UND_exit.py
│       ├── spectrum_analysis_2nd_UND_exit_deltaE_peak_jitter_legend.py
│       ├── spectrum_analysis_2nd_UND_exit_deltaE_peak_jitter_snr.py
│       ├── *.png
│       └── shot_1/
│           ├── built_in_10keV.in              # &importfield + &importbeam + &wake
│           ├── built_in_10keV.lat             # FODO5..FODO10 + UND21 (no chicane)
│           ├── genesis.sh
│           ├── genesis.log
│           └── pngs/
│               ├── current_power_profile_Nz0.py
│               ├── spectra_2eV/power_and_spectra.py
│               └── (same diagnostics set as above)
│
├── 2_stage_FBD_self-seeding_with_ELEGANT_generated_beam/
│   ├── 1st_UND_section/
│   │   ├── make_shots.sh
│   │   ├── run_all_shots_sequential.pbs
│   │   └── shot_1/
│   │       ├── HH_10keV.in                    # &importdistribution <- ../ebeam_data_from_ELEGANT.out.h5
│   │       ├── HH_10keV.lat                   # FORMER + MF (dumpfield) + C + MB (dumpbeam)
│   │       ├── genesis.sh
│   │       └── pngs/…
│   ├── pulse_propagation_before_filtering/
│   │   ├── make_shots.sh
│   │   ├── run_all_shots_sequential.pbs
│   │   └── shot_1/{HH_10keV.in, HH_10keV.lat, genesis.sh, 2d_projected_images.py}
│   ├── FBD_filtering/                         # same layout as scenario A
│   │   ├── FBD_filtering_make_shots_fixed_v2.sh
│   │   ├── FBD_filtering_run_all_shots_sequential_fixed_v2.pbs
│   │   └── shot_1/{run_fbd_filtering.py, fbd_filtering.sh, PATCH_NOTES.md, fbd_modular/, scripts/}
│   ├── pulse_propagation_after_filtering/
│   │   ├── make_shots.sh                      # points &importfield at FBD_filtering/shot_i/…fld.h5
│   │   ├── run_all_shots_sequential.pbs
│   │   └── shot_1/{HH_10keV.in, HH_10keV.lat, genesis.sh, 2d_projected_images.py}
│   └── 2nd_UND_section/
│       ├── make_shots_2nd_UND_section.sh
│       ├── run_all_shots_sequential_2nd_UND_section.pbs
│       ├── current_power_profile_Nz0_100shots_node_jitter_node_range.py
│       ├── gain_curve_latter_time_regions_individual_shots.py
│       ├── spectrum_analysis_2nd_UND_entr.py
│       ├── spectrum_analysis_2nd_UND_exit.py
│       ├── spectrum_analysis_2nd_UND_exit_deltaE_peak_jitter_snr.py
│       ├── *.png
│       └── shot_1/{HH_10keV.in, HH_10keV.lat, genesis.sh, pngs/}
│
├── .gitignore
├── LICENSE
└── README.md
```

Only `shot_1` of each section is tracked; `shot_2 … shot_N` are generated by the corresponding
`make_shots*.sh`. Large binaries (`*.h5`, `*.npz`, `*.npy`, `*.out`, GENESIS numeric-suffix dumps,
scheduler `*.o<jobid>` / `*.e<jobid>` logs) are excluded by `.gitignore`.

---

## The `fbd_modular` package

| Module | Key symbols | What it does |
|---|---|---|
| `config.py` | `CrystalConfig`, `KSpaceFilterConfig`, `ChicaneShiftConfig`, `RuntimeConfig` | Frozen dataclasses holding crystal (name, hkl, thickness, LUT range), k-space (2D LUT path, pitch sign/offset, metadata tolerances), chicane-shift and MPI-rank settings |
| `genesis_io.py` | `read_genesis_field`, `save_genesis_field`, `load_genesis4_field`, `save_filtered_field_h5` | Reads a GENESIS4 `*.fld.h5` (`slicecount`, `gridsize`, `slicespacing`, `wavelength`, `slice000001/field-real|field-imag`, `Meta/Version`) into a `(nslice, nx, ny)` complex array and writes it back in the same layout. Square transverse grids only |
| `crystal_lut.py` | `build_crystalpy_lut_local`, `get_internal_lut`, `crystalpy_transmission_from_internal_lut`, `infer_bragg_angle`, `infer_darwin_width_sigma` | Builds the 1D `T(f)` table by looping `crystalpy` over `lut_n_coarse` photon energies around `omega0 = c k0`, with a process-level cache, optional MPI broadcast, `xraylib` lattice constant lookup and hard-coded fallbacks (diamond / Si / Ge), and linear interpolation (optionally zero outside the LUT range) |
| `filter_1d.py` | `fbd_filtering_chunk` | Pad → `fft` along time (`norm="ortho"`) → multiply by `T(f)` → `ifft` → optional chicane shift → unpad. Warns if `|T| > 1` |
| `filter_kspace_fftw_numba.py` | `fbd_filtering_chunk_kspace`, `make_k_grids`, `infer_pitch_angle_from_kx` | Angle-resolved version: transverse FFT to `(kx, ky)`, map `kx -> pitch offset [urad]`, bilinear lookup into the 2D `(energy offset, pitch offset)` LUT, strict metadata validation against the run config (`crystal_name`, `hkl`, `thickness_m`, `E0_eV`, `lambda_fel_m`, `polarization`). `pyfftw`/`numba` optional |
| `padding.py` | `validate_time_padding_factor`, `pad_time_axis`, `unpad_time_axis` | The asymmetric zero-padding convention described above; rejects odd or `< 2` values of `N_TIMES` |
| `chicane_delay.py` | `read_chicane_delay_from_lattice`, `shift_field_along_time`, `shift_and_unpad_time_axis`, `apply_chicane_delay_shift` | Regex-parses `NAME : CHICANE = { …, delay = … }` from a `.lat` file (handles `#`/`!` comments and Fortran `D` exponents), then samples only the final unpadded window out of the shifted padded array, chunked over transverse pixels so the temporary allocation stays near `FBD_SHIFT_WORK_MB` (default 512 MB) |
| `utils.py` | `print_memory_report`, `print_peak_memory_report` | Current RSS (`memory_profiler` or `psutil`) and process high-water mark (`ru_maxrss` / `/proc/self/status VmHWM`) |

`scripts/build_crystalpy_2d_lut.py` generates the 2D LUT with MPI: pitch rows are split contiguously
across ranks, each rank loops `crystalpy` over the energy grid, and rank 0 saves
`lut2d_pitch_output/crystalpy_2d_complex_lut_pitch_sigma.npz` plus diagnostic maps
(`|T|`, `|T|^2`, `arg T`, `|T - T_inf|^2`, centre slice). Pitch/plane angle conversion goes through
`pal_geometry.PalGeometry`, a PAL-XFEL CrystalGUI-style pitch/roll/yaw model with all epsilon offsets
defaulting to zero.

---

## Requirements

No `requirements.txt` / `environment.yml` is checked in. The list below is taken from the actual
imports in the tracked `.py` files.

**External codes**

- **GENESIS 1.3 Version 4** (`genesis4` binary, run under `mpirun`) — undulator tracking
- **ELEGANT** — only for scenario B, to produce `ebeam_data_from_ELEGANT.out.h5` (not in this repo)

**Python (CPython 3.11 — from the tracked `__pycache__` tags)**

| Package | Used by |
|---|---|
| `numpy` | everything |
| `scipy` (`scipy.constants`, `scipy.fft`, `scipy.interpolate.UnivariateSpline`, `scipy.optimize.curve_fit`, `scipy.signal.find_peaks`/`peak_widths`) | filters, LUT builder, all spectrum/gain analysis |
| `h5py` | GENESIS4 field/output HDF5 I/O |
| `matplotlib` (incl. `matplotlib.colors.LogNorm`, `matplotlib.lines.Line2D`) | every plotting/diagnostic script |
| `crystalpy` (`diffraction.Diffraction`, `diffraction.DiffractionSetupXraylib`, `diffraction.GeometryType.BraggTransmission`, `util.Photon`, `util.Vector`) | `crystal_lut.py`, `build_crystalpy_2d_lut.py`, `fbd_parameters_from_crystalpy.py` |
| `xraylib` | crystal lattice constant lookup (`Crystal_GetCrystal`) |
| `mpi4py` | `build_crystalpy_2d_lut.py` (**required** there — import failure raises); optional MPI broadcast path in `crystal_lut.get_internal_lut` |
| `pyfftw` | `filter_kspace_fftw_numba.py` — **optional**, falls back to `scipy.fft` |
| `numba` (`njit`, `prange`) | `filter_kspace_fftw_numba.py` — **optional**, falls back to pure Python loops |
| `psutil` | `fbd_modular/utils.py` memory reporting — optional |
| `memory_profiler` | `fbd_modular/utils.py`, preferred over `psutil` if importable — optional |

Standard library used: `os`, `sys`, `re`, `glob`, `time`, `resource`, `datetime`, `pathlib`,
`dataclasses`, `multiprocessing` (`Pool`, `cpu_count`, in
`1st_UND_section/spectrum_analysis_filtering_efficiency.py`).

Two separate conda environments are referenced by the job scripts: `genesis4` (holds `genesis4` and
its `mpirun`) and `PP` (the Python analysis/FBD environment, with its own `mpirun`).

---

## Execution environment

These simulations were run on the **PAL (Pohang Accelerator Laboratory) Linux cluster** under a
**PBS Pro / Torque** scheduler (`#PBS` directives, `$PBS_NODEFILE`, `$PBS_O_WORKDIR`, queue `workq`).

| Stage | Parallelism | Resource request in the tracked scripts |
|---|---|---|
| 1st / 2nd undulator section (GENESIS4) | MPI | `select=15:ncpus=20:mpiprocs=20` (300 ranks); `mpirun -hostfile $PBS_NODEFILE -n $NPROC genesis4 <input>.in` |
| pulse propagation runs (GENESIS4) | MPI | `select=10:ncpus=20:mpiprocs=20` (200 ranks) |
| FBD filtering (`run_fbd_filtering.py`) | **single process — MPI is refused** | `select=1:mpiprocs=1`. The driver inspects `OMPI_COMM_WORLD_SIZE`, `PMI_SIZE`, `PMIX_SIZE`, `MPI_LOCALNRANKS`, `SLURM_NTASKS` and raises if any is `> 1` |
| 2D crystal LUT (`build_crystalpy_2d_lut.py`) | MPI | `select=1:ncpus=20:mpiprocs=20` |
| sequential ensembles (`*_run_all_shots_sequential*.pbs`) | one job, shots run back to back | 30–100 shots depending on the script |

Memory is the practical limit for the filtering step: a padded field of e.g. `(63600, 22801)`
complex128 is tens of GB, which is why the chicane shift is computed as a chunked, memory-bounded
sampling of the padded array (`FBD_SHIFT_WORK_MB`) rather than as a full shifted copy. Every run
prints current and peak RSS.

> **All paths are hard-coded for the original PAL environment.** Job scripts point at
> `/home4/pal/kmoon/anaconda3/envs/{genesis4,PP}/bin/...` and `BASE_DIR` values under
> `/home4/pal/kmoon/GENESIS/...`; `&importfield` / `&importbeam` in the `.in` files and
> `INPUT_H5` / `CHICANE_LATTICE_PATH` in `run_fbd_filtering.py` do the same. These must be edited
> before running anywhere else. The `FBD_filtering` and `2nd_UND_section` ensemble scripts do accept
> `BASE_DIR`, `PYTHON_BIN`, `N_SHOTS`, `FIELD_BASE_DIR`, `BEAM_BASE_DIR`, `SOURCE_FIELD_BASE`,
> `CHICANE_LATTICE_MODE` etc. as environment-variable overrides; `1st_UND_section/make_shots.sh` and
> the GENESIS `.pbs`/`genesis.sh` wrappers do not.

---

## How to run

Below is scenario A. Scenario B is identical except for the directory and file names
(`HH_10keV.*` instead of `built_in_10keV.*`) and the two extra propagation stages.

### 1. First undulator section — SASE + field/beam dump

```bash
cd 2_stage_FBD_self-seeding_with_GENESIS_built_in_beam/1st_UND_section/shot_1
qsub genesis.sh
# equivalently: mpirun -n <N> genesis4 built_in_10keV.in > genesis.log
```

Produces `built_in_10keV.out.h5`, plus `built_in_10keV.<step>.fld.h5` and
`built_in_10keV.<step>.par.h5` at the marker (`1561` in the tracked configuration).

Shot ensemble (shot noise statistics — `seed` is set equal to the shot number):

```bash
cd 2_stage_FBD_self-seeding_with_GENESIS_built_in_beam/1st_UND_section
./make_shots.sh                       # edit BASE_DIR and the seq range inside first
qsub run_all_shots_sequential.pbs     # runs shot_1..60 one after another
```

### 2. FBD filtering

```bash
cd ../FBD_filtering/shot_1
# edit the "user settings" block at the top of run_fbd_filtering.py
qsub fbd_filtering.sh
# equivalently: python run_fbd_filtering.py > fbd_filtering.log 2>&1   (single process only)
```

Writes `genesis_fbd_filtered.fld.h5`.

For `FILTER_MODE = "kspace"`, build the 2D LUT once beforehand (edit the parameters in the
`__main__` block of `build_crystalpy_2d_lut.py` — they currently read `Eph_kev = 5.0`,
`hkl = (2, 2, 0)`, `thickness = 100 um`, `±10 eV × 1001`, `±100 urad × 1001`, sigma polarization):

```bash
cd scripts
qsub build_crystalpy_2d_lut.sh
# equivalently: mpirun -n <N> python build_crystalpy_2d_lut.py > build_crystalpy_2d_lut.log
```

Ensemble:

```bash
cd 2_stage_FBD_self-seeding_with_GENESIS_built_in_beam/FBD_filtering
N_SHOTS=30 ./FBD_filtering_make_shots_fixed_v2.sh
N_SHOTS=30 qsub FBD_filtering_run_all_shots_sequential_fixed_v2.pbs
```

Both scripts read `INPUT_H5` and `CHICANE_LATTICE_PATH` out of `shot_1/run_fbd_filtering.py`,
substitute `/shot_1/` → `/shot_i/`, and patch each shot's copy in place. `INPUT_H5` must therefore
contain a literal `/shot_1/` segment. `CHICANE_LATTICE_MODE` chooses between `shared`, `per_shot` and
`auto` (per-shot lattice if it exists, else shot_1's).

### 3. (Scenario B only) Field propagation through the chicane drift

```bash
cd 2_stage_FBD_self-seeding_with_ELEGANT_generated_beam/pulse_propagation_before_filtering
./make_shots.sh && qsub run_all_shots_sequential.pbs     # before FBD_filtering
cd ../pulse_propagation_after_filtering
./make_shots.sh && qsub run_all_shots_sequential.pbs     # after FBD_filtering
```

### 4. Second undulator section — seeded amplification

```bash
cd 2_stage_FBD_self-seeding_with_GENESIS_built_in_beam/2nd_UND_section_20MeV/shot_1
# check &importfield / &importbeam paths in built_in_10keV.in
qsub genesis.sh
```

Ensemble:

```bash
cd ..
NSHOTS=100 ./make_shots_2nd_UND_section.sh
qsub run_all_shots_sequential_2nd_UND_section.pbs
```

### 5. Analysis

```bash
# per shot
cd shot_1/pngs && python GENESIS_sim_check_2.py && python current_power_profile_Nz0.py
cd spectra_2eV && python power_and_spectra.py

# across the ensemble (edit BASE_DIR / SHOT_NUMBERS at the top of each script)
cd 2_stage_FBD_self-seeding_with_GENESIS_built_in_beam/2nd_UND_section_20MeV
python spectrum_analysis_2nd_UND_exit_deltaE_peak_jitter_snr.py
```

To inspect a filtering run directly:

```bash
cd FBD_filtering/shot_1/scripts
python diagnose_fbd_filtering.py        # spectra and time profiles, output under diagnostics_fbd/
python 2d_projected_images_modified.py  # Field_projected_on_xy.png, Field_projected_on_xz_with_1D.png
```

---

## Configuration reference

### `run_fbd_filtering.py` — user settings block

| Setting | Tracked value (scenario A / B) | Meaning |
|---|---|---|
| `INPUT_H5` | 1st-section `*.fld.h5` / `pulse_propagation_before_filtering` output | GENESIS field to filter |
| `OUTPUT_H5` | `./genesis_fbd_filtered.fld.h5` | filtered seed field |
| `FILTER_MODE` | `"1d"` / `"1d"` | `"1d"` or `"kspace"` |
| `CRYSTAL_NAME`, `HKL`, `CRYSTAL_THICKNESS_M` | `Diamond`, `(3, 3, -3)`, `100e-6` | crystal, reflection, thickness |
| `N_TIMES` | `8` / `4` | time-axis zero-padding factor (even, `>= 2`) |
| `LUT_FMIN_HZ`, `LUT_FMAX_HZ`, `LUT_N_COARSE` | `-5e15`, `+5e15`, `4001` | 1D LUT frequency grid (offsets from the FEL carrier) |
| `LUT_EXTRAPOLATE_ZERO` | `False` | if `True`, `T = 0` outside the LUT range instead of edge-holding |
| `APPLY_CHICANE_DELAY_SHIFT` | `False` / `True` | apply the chicane delay to the field in software |
| `CHICANE_LATTICE_PATH`, `CHICANE_ELEMENT_NAME` | 1st-section `.lat`, `"C"` | where to read `delay` from |
| `CHICANE_SHIFT_DIRECTION` | `"forward"` | **physical** field-profile motion, not an array-index sign. `forward` ⇒ `out[i] = in[i - shift]`, i.e. towards higher slice indices |
| `LUT2D_NPZ_PATH` | `./scripts/lut2d_pitch_output/crystalpy_2d_complex_lut_pitch_sigma.npz` | k-space mode only |
| `LUT2D_STRICT_METADATA`, `LUT2D_LAMBDA_RTOL`, `LUT2D_THICKNESS_RTOL` | `True`, `1e-6`, `1e-9` | abort if the LUT was built for a different crystal/wavelength/thickness |
| `PITCH_SIGN`, `PITCH_ZERO_OFFSET_URAD` | `1.0`, `0.0` | PAL pitch-convention calibration |
| `SEED_FIELD_AMPLITUDE_SCALE` | `1.0` | declared in the settings block |

### Environment variables

| Variable | Default | Effect |
|---|---|---|
| `FBD_SHIFT_WORK_MB` | `512` | approximate temporary work memory per interpolation chunk during the chicane shift |
| `FBD_FFT_THREADS` | auto | thread count for the `pyfftw` k-space path |
| `FBD_FFTW_PLANNER` | `FFTW_MEASURE` | FFTW planner effort |

### GENESIS parameters common to both scenarios

`lambda0 = 1.2398419843320028e-10 m` (10 keV), `delz = 0.026`, `npart = 8192`, `nbins = 4`,
`shotnoise` on, `zmatch = 12.084 m`, `ngrid = 151`, `dgrid = 120 um`, `waist_size = 30 um`,
undulator `lambdau = 26 mm`, `nwig = 192`, `aw ≈ 1.3223` (scenario B tapers `aw` undulator by
undulator). Scenario A: `gamma0 = 16984`, `slen = 28.81 um`, `sample = 20`, flat-top current
`c0 = 4 kA` over `s = 8.54–19.21 um`. Scenario B: `gamma0 = 17002`, `s0 = -40 um`, `slen = 60 um`,
`sample = 40`, ELEGANT distribution with `charge = 191.5 pC`. Resistive-wall `&wake`
(`radius = 4.5 mm`, `conductivity = 3.03e7 S/m`, round pipe) is enabled everywhere except the
scenario-A first section.

---

## File formats

| Pattern | What it is |
|---|---|
| `*.in` | GENESIS4 main input (namelists `&setup`, `&lattice`, `&time`, `&field`, `&profile_step`, `&profile_polynom`, `&beam`, `&importdistribution`, `&importfield`, `&importbeam`, `&wake`, `&write`, `&track`) |
| `*.lat` | GENESIS4 lattice: `DRIFT`, `QUADRUPOLE`, `UNDULATOR`, `CHICANE`, `MARKER`, `LINE`. `CHICANE`'s `delay` is a **length in meters**; the temporal delay is `delay / c` |
| `*.out.h5` | GENESIS4 main output (power, bunching, beam and field statistics vs. `z` and slice) — input to every analysis script |
| `*.<step>.fld.h5` | field dump at a `dumpfield = 1` marker; `slicecount`, `gridsize`, `slicespacing`, `wavelength`, `refposition`, `gridpoints`, `slice%06d/field-real|field-imag`, `Meta/Version` |
| `*.<step>.par.h5` | particle dump at a `dumpbeam = 1` marker, re-imported via `&importbeam` |
| `genesis_fbd_filtered.fld.h5` | the FBD-filtered seed field, written in the same layout |
| `ebeam_data_from_ELEGANT.out.h5` | ELEGANT electron distribution for scenario B — **not included in this repository** |
| `crystalpy_2d_complex_lut_pitch_sigma.npz` | 2D `(energy offset, pitch offset)` complex crystal LUT with metadata (`crystal_name`, `hkl`, `thickness_m`, `E0_eV`, `lambda_fel_m`, `polarization`) |
| `genesis.log`, `fbd_filtering.log`, `build_crystalpy_2d_lut.log` | stdout of the corresponding driver |

---

## Analysis and plotting scripts

All of them are standalone: parameters live in a `# User settings` block at the top of the file and
are edited in place. Nothing takes command-line arguments.

**Per shot (`shot_N/pngs/`)**

| Script | Output |
|---|---|
| `GENESIS_sim_check_1.py` | lattice layout (`aw`, quadrupole `k1` vs. `z`) |
| `GENESIS_sim_check_2.py` | current/energy profiles, beam size vs. `z`, energy, bunching |
| `bunching_waterfall.py` | bunching(`t`, `z`) waterfall |
| `2d_projected_images.py` | field projected on `xy` and `xz` from a `*.fld.h5` |
| `current_power_profile_Nz0.py` | current and radiation power at one `z` index |
| `spectra/spectra.py`, `spectra_2eV/power_and_spectra.py` | far-field spectrum, spectral phase and phase slope, with zero padding (`ZPAD_FACTOR` 4–8) |
| `count_spike_with_spacing.py` | SASE spike counting and spacing statistics (`find_peaks` / `peak_widths`) |
| `beam_energy_dist/beam_energy_dist.py` | slice energy distribution |

**Per section (ensemble level)**

| Script | Output |
|---|---|
| `gain_curve_former.py`, `gain_curve_latter_time_regions_individual_shots.py` | pulse-energy gain curves, split by time region (FBD wake vs. rest), per shot and averaged |
| `gain-stability.py` | mean pulse energy and shot-to-shot fluctuation vs. `z` |
| `spectrum_analysis*.py` | averaged spectra (`UnivariateSpline` fits), bandwidth, peak position jitter, SNR, relative to the mean-spectrum centre |
| `spectrum_analysis_varying_filtering_width.py`, `spectrum_analysis_filtering_efficiency.py` | scan of a synthetic filtering bandwidth (`N_WIDTH = 1000`) and the resulting seeding efficiency (parallelized with `multiprocessing.Pool`) |
| `plot_fluctuation_vs_z_at_width.py` | `ΔW/ΔE` fluctuation vs. `z` at a fixed filtering width |
| `current_power_profile_Nz0_100shots_node_jitter*.py` | seed-power node position/amplitude jitter over 100 shots |

---

## License

MIT — see [`LICENSE`](LICENSE).

Copyright (c) Kook Jin Moon, Pohang Accelerator Laboratory.

Note that GENESIS 1.3 Version 4, ELEGANT, `crystalpy` and `xraylib` are separate projects with their
own licenses and are not distributed here.

---

## Citation

If you use this code, please cite this repository together with
[GENESIS 1.3 Version 4](https://github.com/svenreiche/Genesis-1.3-Version4) and
[crystalpy](https://github.com/oasys-kit/crystalpy) per their own citation guidance.

**Author:** Kook Jin Moon, Pohang Accelerator Laboratory (PAL).

---

## TODO

Things that cannot be determined from the code in this repository:

1. **Associated publication / DOI.** No paper, preprint or dataset DOI is referenced anywhere in the
   repository. Add it to the Citation section (and a `CITATION.cff`) once available.
2. **GENESIS 1.3 Version 4 version.** The job scripts call a `genesis4` binary from the
   `genesis4` conda environment, but no version, tag or commit is recorded. Pin it.
3. **ELEGANT input for `ebeam_data_from_ELEGANT.out.h5`.** Scenario B's `&importdistribution` reads a
   191.5 pC "head-horn" distribution that is neither included nor described. Add the ELEGANT lattice /
   run script, or document where the file comes from and how it is converted to GENESIS4 HDF5.
4. **Meaning of the `2nd_UND_section_20MeV` directory name.** The lattice and input file in that
   directory contain no 20 MeV quantity (`gamma0 = 16984`, i.e. ≈ 8.68 GeV) — presumably a chicane or
   energy-loss/modulation setting from a scan, but it cannot be inferred. Document or rename.
5. **Cluster and toolchain details.** The scripts confirm PBS with queue `workq` and nodes of 20 cores,
   but not the cluster name, OS, PBS flavour/version, MPI implementation and version, or the
   `crystalpy` / `xraylib` / `numba` / `pyfftw` versions actually used. Record them (and add a
   `requirements.txt` or `environment.yml` for the `PP` environment).
6. **Python version floor.** The tracked `__pycache__` files are `cpython-311`, and the code uses
   `X | Y` annotations under `from __future__ import annotations`, but no minimum is declared. State
   the supported range.
7. **Portability of hard-coded paths.** `1st_UND_section/make_shots.sh`, `genesis.sh` and the GENESIS
   `.pbs` wrappers embed `/home4/pal/kmoon/...` absolute paths and fixed shot counts. Decide whether
   to parametrize them the way the `FBD_filtering` / `2nd_UND_section` scripts already are.
8. **Reference results.** The tracked `.png` files show representative output, but the parameter set
   that produced each one (shot count, filter mode, `N_TIMES`) is not recorded alongside them. Add
   captions or a small results index if these figures are meant to be reproducible.
9. **`SEED_FIELD_AMPLITUDE_SCALE`.** It is defined in the settings block of `run_fbd_filtering.py` but
   never read anywhere in the pipeline. Either wire it into the filter or remove it.
