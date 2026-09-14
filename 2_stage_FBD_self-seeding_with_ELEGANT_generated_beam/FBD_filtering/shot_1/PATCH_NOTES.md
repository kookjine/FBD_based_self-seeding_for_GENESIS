# FBD filtering patched package

## Applied changes

1. Centralized time-axis padding
   - `fbd_modular/padding.py` owns `validate_time_padding_factor`, `pad_time_axis`, and `unpad_time_axis`.
   - `filter_1d.py` no longer defines duplicate padding functions.
   - `filter_kspace_fftw_numba.py` also uses the shared padding/unpadding functions.
   - `N_TIMES` must be an even integer greater than or equal to 2. Odd values such as 3 or 5 fail early.

2. Removed MPI launch from field filtering
   - `fbd_filtering.sh` runs `run_fbd_filtering.py` as a single Python process.
   - `run_fbd_filtering.py` checks common MPI environment variables and refuses multi-rank execution.
   - MPI use remains appropriate for `scripts/build_crystalpy_2d_lut.sh`.

3. Added k-space 2D LUT metadata validation
   - k-space mode prints LUT metadata: `crystal_name`, `hkl`, `thickness_m`, `E0_eV`, `lambda_fel_m`, and `polarization`.
   - The LUT metadata is compared against the run configuration and the input field wavelength.
   - By default, mismatches raise an error. This is controlled by `LUT2D_STRICT_METADATA` in `run_fbd_filtering.py`.

4. Added GENESIS chicane-delay field shift
   - `run_fbd_filtering.py` reads the chicane delay from the lattice file specified by `CHICANE_LATTICE_PATH`.
   - The default path is:
     `/home4/pal/kmoon/GENESIS/built_in_tests/SS_scanning_delay/delay_26fs/SS_chicane_passing/shot_1/built_in_5keV.lat`
   - The default chicane element name is `C`.
   - The lattice `delay` value is interpreted as a length in meters and converted to temporal delay using `delay / c`.
   - After the FBD inverse FFT, the filtered field is shifted forward in the padded time window before cropping back to the original GENESIS window.
   - This avoids clipping the FBD wake by shifting an already-unpadded array.
   - `CHICANE_SHIFT_DIRECTION` names the physical field motion in the GENESIS window, not the raw array-index direction.
   - With the GENESIS slice convention used here, `CHICANE_SHIFT_DIRECTION = "forward"` evaluates `output[i] = input[i - shift_slices]`, so the sampled field profile moves toward higher slice indices.
   - `CHICANE_SHIFT_DIRECTION = "backward"` evaluates `output[i] = input[i + shift_slices]`, so the sampled field profile moves toward lower slice indices.
   - Vacated slices are zero-filled, not wrapped.
   - Fractional-slice delay is supported by linear interpolation along the GENESIS slice axis.

5. Related robustness updates
   - `scripts/build_crystalpy_2d_lut.py` writes LUT output relative to the script directory, matching `./scripts/lut2d_pitch_output/...` in the main driver.
   - `fbd_modular/utils.py` has a fallback when `memory_profiler` is unavailable.

## Important settings

In `run_fbd_filtering.py`:

```python
N_TIMES = 4
LUT2D_STRICT_METADATA = True
LUT2D_LAMBDA_RTOL = 1.0e-6
LUT2D_THICKNESS_RTOL = 1.0e-9

APPLY_CHICANE_DELAY_SHIFT = True
CHICANE_LATTICE_PATH = "/home4/pal/kmoon/GENESIS/built_in_tests/SS_scanning_delay/delay_26fs/SS_chicane_passing/shot_1/built_in_5keV.lat"
CHICANE_ELEMENT_NAME = "C"
CHICANE_SHIFT_DIRECTION = "forward"
```

If an existing k-space LUT was generated before metadata fields were added, rebuild it with `scripts/build_crystalpy_2d_lut.py` or set `LUT2D_STRICT_METADATA = False` temporarily.

## Validation performed

The patched package was syntax-compiled with `python -m compileall`. Basic tests were run for:

- time padding validation,
- 2D LUT metadata consistency checks from the previous patch,
- GENESIS chicane lattice delay parsing,
- forward/backward zero-filled field shifts using the corrected GENESIS field-motion convention,
- fractional-slice field shifts.

Additional validation in this version checked that the chicane-delay shift is applied before `unpad_time_axis()` in both 1D and k-space filtering paths.

A full GENESIS H5 filtering run was not executed in this environment because the PAL file paths and runtime environment are not available here.

## Chicane shift placement update

Earlier versions applied the chicane-delay shift after the padded FBD result had already been cropped back to the original number of GENESIS slices.  That could zero-fill over the tail of the FBD wake when the shifted pulse approached the end of the saved window.

This version applies the shift inside the padded time array immediately after the inverse FFT and before `unpad_time_axis()`.  The final saved field is still cropped to the original GENESIS slice count, but the crop is taken after the shifted wake has been formed inside the padded working window.

## Memory fix for shifted padded window

The first pre-unpad shift implementation allocated the full shifted padded array.  For a large field such as `(63600, 22801)` this can require tens of GB, and the fractional interpolation step can create another large temporary array.

This version replaces that operation with `extract_shifted_window_from_padded()` in `fbd_modular/chicane_delay.py`.  It computes only the final cropped GENESIS window from the padded filtered array:

```python
shifted_padded = shift_field_along_time(data_padded, shift_slices, direction)
output = shifted_padded[n_pad_before:n_pad_before + original_slices]
```

but without allocating `shifted_padded`.  Spatial points are processed in chunks during fractional interpolation, so the shift still happens mathematically before cropping while avoiding the previous large temporary allocation.

## 2026-05-19 memory-bounded chicane shifted-unpad fix

The previous pre-unpad chicane shift constructed a full shifted padded copy and
used broadcasted interpolation over all transverse pixels at once.  For a field
with shape similar to `(63600, 22801)`, that could allocate an additional
~19 GB temporary array during interpolation and trigger a NumPy ArrayMemoryError.

Changes:

- Added `shift_and_unpad_time_axis()` in `fbd_modular/chicane_delay.py`.
- The chicane delay shift is still applied inside the padded time window, but
  only the final unpadded GENESIS window is sampled and returned.
- Interpolation over transverse pixels is chunked to bound temporary memory.
- `FBD_SHIFT_WORK_MB` can be set to tune the approximate temporary work-memory
  target per interpolation chunk.  Default: 512 MB.
- `filter_1d.py` now avoids forming the broadcasted full-size `R00` magnitude
  array and applies the 1D response in place to reduce peak memory.

## Peak process memory reporting update

- Added `peak_memory_gb()` and `print_peak_memory_report()` in `fbd_modular/utils.py`.
- `run_fbd_filtering.py` now prints the Python process peak RSS at script exit.
- The final peak report is emitted from a `finally` block, so it is also printed when the run aborts after startup.
- The value is the process high-water mark from `ru_maxrss` or `/proc/self/status` `VmHWM`; it is not the total node-memory peak.
