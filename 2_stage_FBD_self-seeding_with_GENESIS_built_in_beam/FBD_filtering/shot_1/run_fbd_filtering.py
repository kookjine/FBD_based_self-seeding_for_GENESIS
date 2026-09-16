#!/usr/bin/env python3
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fbd_modular.config import CrystalConfig, KSpaceFilterConfig, RuntimeConfig, ChicaneShiftConfig
from fbd_modular.genesis_io import load_genesis4_field, save_filtered_field_h5
from fbd_modular.utils import print_memory_report, print_peak_memory_report
from fbd_modular.padding import validate_time_padding_factor
from fbd_modular.chicane_delay import read_chicane_delay_from_lattice

# user settings
# Every setting below is a plain literal so that the per-shot helper scripts
# can patch it with sed.  Any of them can also be overridden at run time by
# exporting FBD_<NAME>, for example FBD_INPUT_H5 or FBD_N_TIMES (see setting()).
INPUT_H5 = "/home4/pal/kmoon/GENESIS/built_in_tests/SS_10keV_36fs/without_chirp/1st_UND_section/shot_1/built_in_10keV.1561.fld.h5"
OUTPUT_H5 = "./genesis_fbd_filtered.fld.h5"
FILTER_MODE = "1d"   # "1d" or "kspace"
SEED_FIELD_AMPLITUDE_SCALE = 1.0

# GENESIS chicane-delay field shift.
# The shift is applied after the FBD inverse FFT but before the padded time
# window is cropped back to the original GENESIS window.  This avoids clipping
# the FBD wake by avoiding a shift of an already-cropped array.
#
# In a GENESIS chicane, electron delay appears as a forward shift of the
# radiation field in the simulation window.  The direction below describes
# physical field-profile motion, not the sign of the slice-index operation.
# For the verified PAL/GENESIS slice convention, field forward is implemented
# as output[i] = input[i - shift_slices], so the pulse peak moves to a higher
# slice index.  The lattice delay is stored as a length in meters, so temporal
# delay is delay / c.
APPLY_CHICANE_DELAY_SHIFT = False
CHICANE_LATTICE_PATH = "/home4/pal/kmoon/GENESIS/built_in_tests/SS_10keV_36fs/without_chirp/1st_UND_section/shot_1/built_in_10keV.lat"
CHICANE_ELEMENT_NAME = "C"
CHICANE_SHIFT_DIRECTION = "forward"

CRYSTAL_NAME = "Diamond"
HKL = (3, 3, -3)
CRYSTAL_THICKNESS_M = 100e-6
N_TIMES = 8

# 1D internal crystal LUT settings
LUT_FMIN_HZ = -5.0e15
LUT_FMAX_HZ = 5.0e15
LUT_N_COARSE = 4001
LUT_EXTRAPOLATE_ZERO = False

# k-space 2D pitch LUT settings
LUT2D_NPZ_PATH = "./scripts/lut2d_pitch_output/crystalpy_2d_complex_lut_pitch_sigma.npz"
PITCH_SIGN = 1.0
PITCH_ZERO_OFFSET_URAD = 0.0
LUT2D_EXTRAPOLATE_ZERO = True
LUT2D_STRICT_METADATA = True
LUT2D_LAMBDA_RTOL = 1.0e-6
LUT2D_THICKNESS_RTOL = 1.0e-9



def normalize_filter_mode(mode: str) -> str:
    value = str(mode).strip().lower()
    if value not in {"1d", "kspace"}:
        raise ValueError(f"FILTER_MODE must be '1d' or 'kspace', got {mode!r}")
    return value



def setting(name: str):
    """Return a user setting from the block above, with an optional env override.

    Every setting can be overridden without editing this file by exporting
    ``FBD_<NAME>``, e.g. ``FBD_INPUT_H5``, ``FBD_OUTPUT_H5``, ``FBD_N_TIMES``,
    ``FBD_FILTER_MODE``, ``FBD_APPLY_CHICANE_DELAY_SHIFT`` or
    ``FBD_CHICANE_LATTICE_PATH``.  The literal assignments above stay the
    defaults, so the per-shot scripts can keep patching them with sed.
    """
    default = globals()[name]
    raw = os.environ.get(f"FBD_{name}")
    if raw is None:
        return default
    raw = raw.strip()
    if isinstance(default, bool):
        if raw.lower() in {"1", "true", "yes", "on"}:
            return True
        if raw.lower() in {"0", "false", "no", "off"}:
            return False
        raise ValueError(f"FBD_{name} must be a boolean, got {raw!r}")
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    return raw


def ensure_parent_dir(filepath: str):
    parent = os.path.dirname(os.path.abspath(filepath))
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)

def resolve_project_path(filepath: str) -> str:
    path = Path(filepath).expanduser()
    if path.is_absolute():
        return str(path)
    return str((ROOT_DIR / path).resolve())


def ensure_single_process_execution() -> None:
    size_keys = [
        "OMPI_COMM_WORLD_SIZE",
        "PMI_SIZE",
        "PMIX_SIZE",
        "MPI_LOCALNRANKS",
        "SLURM_NTASKS",
    ]
    for key in size_keys:
        value = os.environ.get(key)
        if value is None:
            continue
        try:
            size = int(value)
        except ValueError:
            continue
        if size > 1:
            raise RuntimeError(
                "run_fbd_filtering.py is a single-process field filtering driver. "
                "Do not launch it with mpirun using more than one rank. "
                "Use scripts/build_crystalpy_2d_lut.sh for MPI LUT generation only."
            )


def run_pipeline(t0_script: float) -> None:
    ensure_single_process_execution()

    # User settings, after applying any FBD_* environment overrides.
    input_h5 = setting("INPUT_H5")
    output_h5 = setting("OUTPUT_H5")
    n_times = setting("N_TIMES")
    validate_time_padding_factor(n_times)

    runtime = RuntimeConfig(rank=0, comm=None)
    filter_mode = normalize_filter_mode(setting("FILTER_MODE"))

    crystal = CrystalConfig(
        crystal_name=CRYSTAL_NAME,
        h=HKL[0],
        k=HKL[1],
        l=HKL[2],
        d_crystal=CRYSTAL_THICKNESS_M,
        lut_fmin=LUT_FMIN_HZ,
        lut_fmax=LUT_FMAX_HZ,
        lut_n_coarse=LUT_N_COARSE,
        extrapolate_zero=LUT_EXTRAPOLATE_ZERO,
    )
    kcfg = KSpaceFilterConfig(
        n_times=n_times,
        lut2d_npz_path=resolve_project_path(LUT2D_NPZ_PATH),
        lut2d_extrapolate_zero=LUT2D_EXTRAPOLATE_ZERO,
        lut2d_strict_metadata=LUT2D_STRICT_METADATA,
        lut2d_lambda_rtol=LUT2D_LAMBDA_RTOL,
        lut2d_thickness_rtol=LUT2D_THICKNESS_RTOL,
        pitch_sign=PITCH_SIGN,
        pitch_zero_offset_urad=PITCH_ZERO_OFFSET_URAD,
        print_freq_range=True,
    )
    chicane_shift = ChicaneShiftConfig(
        enabled=setting("APPLY_CHICANE_DELAY_SHIFT"),
        lattice_path=resolve_project_path(setting("CHICANE_LATTICE_PATH")),
        element_name=CHICANE_ELEMENT_NAME,
        field_direction=CHICANE_SHIFT_DIRECTION,
    )

    print("[INFO] ==================================================", flush=True)
    print(f"[INFO] Running FBD filtering, FILTER_MODE = {filter_mode}")
    print(f"[INFO] INPUT_H5  = {input_h5}")
    print(f"[INFO] OUTPUT_H5 = {output_h5}")
    print(f"[INFO] crystal   = {CRYSTAL_NAME} {HKL}, thickness = {CRYSTAL_THICKNESS_M:.6e} m")
    print(f"[INFO] N_TIMES   = {n_times}", flush=True)
    print(f"[INFO] APPLY_CHICANE_DELAY_SHIFT = {chicane_shift.enabled}", flush=True)
    if chicane_shift.enabled:
        print(f"[INFO] CHICANE_LATTICE_PATH = {chicane_shift.lattice_path}", flush=True)
        print(f"[INFO] CHICANE_ELEMENT_NAME = {chicane_shift.element_name}", flush=True)
        print(f"[INFO] CHICANE_SHIFT_DIRECTION = {chicane_shift.field_direction} (physical field direction)", flush=True)
    if filter_mode == "1d":
        print(f"[INFO] LUT_FMIN_HZ = {LUT_FMIN_HZ:.6e}")
        print(f"[INFO] LUT_FMAX_HZ = {LUT_FMAX_HZ:.6e}")
        print(f"[INFO] LUT_N_COARSE = {LUT_N_COARSE}")
        print(f"[INFO] LUT_EXTRAPOLATE_ZERO = {LUT_EXTRAPOLATE_ZERO}")
    else:
        print("[INFO] PAL-XFEL convention: crystal pitch response uses x-z plane only (KX only)")
        print(f"[INFO] LUT2D     = {kcfg.lut2d_npz_path}")
        print(f"[INFO] LUT2D_STRICT_METADATA = {LUT2D_STRICT_METADATA}")
        print(f"[INFO] LUT2D_LAMBDA_RTOL = {LUT2D_LAMBDA_RTOL:.3e}")
        print(f"[INFO] LUT2D_THICKNESS_RTOL = {LUT2D_THICKNESS_RTOL:.3e}")
        print(f"[INFO] pitch_sign = {PITCH_SIGN}")
        print(f"[INFO] pitch_zero_offset_urad = {PITCH_ZERO_OFFSET_URAD}")
        print(f"[INFO] LUT2D_EXTRAPOLATE_ZERO = {LUT2D_EXTRAPOLATE_ZERO}")
        print(f"[INFO] FBD_FFT_THREADS = {os.environ.get('FBD_FFT_THREADS', '(auto)')}")
        print(f"[INFO] FBD_FFTW_PLANNER = {os.environ.get('FBD_FFTW_PLANNER', 'FFTW_MEASURE')}")
    print("[INFO] ==================================================", flush=True)

    chicane_delay_info = None
    if chicane_shift.enabled:
        chicane_delay_info = read_chicane_delay_from_lattice(
            lattice_path=chicane_shift.lattice_path,
            element_name=chicane_shift.element_name,
        )
        print("[INFO] Read GENESIS chicane-delay information", flush=True)
        print(f"[INFO] chicane element = {chicane_delay_info.element_name}", flush=True)
        print(f"[INFO] chicane delay length = {chicane_delay_info.delay_m:.12e} m", flush=True)
        print(f"[INFO] chicane delay time   = {chicane_delay_info.delay_s:.12e} s", flush=True)

    t0_load = time.time()
    field, meta = load_genesis4_field(input_h5)
    print(f"[INFO] Loaded input field in {time.time() - t0_load:.2f} s")
    print(f"[INFO] field.shape = {field.shape}")

    if field.ndim != 3:
        raise ValueError(f"Expected 3D field array (nslice, nx, ny), got shape={field.shape}")

    nslice, nx, ny = field.shape
    data_chunk = field.reshape(nslice, nx * ny)
    tspacing = float(meta["tspacing"])
    lambda_fel = float(meta["wavelength"])
    dx = float(meta["dx"])
    dy = float(meta["dy"])

    print(f"[INFO] nslice     = {nslice}")
    print(f"[INFO] nx, ny     = {nx}, {ny}")
    print(f"[INFO] tspacing   = {tspacing:.6e} s")
    print(f"[INFO] lambda_fel = {lambda_fel:.6e} m")
    print(f"[INFO] dx, dy     = {dx:.6e}, {dy:.6e} m")

    padded_shift_slices = None
    if chicane_shift.enabled:
        if chicane_delay_info is None:
            raise RuntimeError("Internal error: chicane_delay_info was not initialized")
        padded_shift_slices = float(chicane_delay_info.delay_s) / tspacing
        n_pad_before_preview = (n_times // 2) * nslice
        n_pad_after_preview = (n_times // 2 - 1) * nslice
        print("[INFO] Chicane-delay shift will be applied inside the padded FBD window", flush=True)
        print("[INFO] shift timing = after FBD inverse FFT, before zero-padding crop", flush=True)
        print(f"[INFO] field time spacing   = {tspacing:.12e} s", flush=True)
        print(f"[INFO] applied field shift  = {padded_shift_slices:.6f} slices", flush=True)
        print(f"[INFO] padded slices before = {n_pad_before_preview}", flush=True)
        print(f"[INFO] padded slices after  = {n_pad_after_preview}", flush=True)
        print(
            "[INFO] shift convention: direction is physical field motion, not array-index motion",
            flush=True,
        )
        print(
            "[INFO] forward field shift uses output[i] = input[i - shift_slices] "
            "and moves the sampled profile toward higher slice indices",
            flush=True,
        )
        print(
            f"[INFO] FBD_SHIFT_WORK_MB = {os.environ.get('FBD_SHIFT_WORK_MB', '512')} "
            "(temporary work-memory target for shifted unpad)",
            flush=True,
        )
        direction_key = str(chicane_shift.field_direction).strip().lower()
        if direction_key == "forward" and padded_shift_slices > float(n_pad_after_preview):
            print(
                "[WARN] The requested forward field shift is larger than the trailing padded region. "
                "Increase N_TIMES if the shifted FBD wake is still clipped.",
                flush=True,
            )
        elif direction_key == "backward" and padded_shift_slices > float(n_pad_before_preview):
            print(
                "[WARN] The requested backward field shift is larger than the leading padded region. "
                "Increase N_TIMES if the shifted FBD wake is still clipped.",
                flush=True,
            )

    print_memory_report(runtime.rank, prefix="before filtering")

    t0_filter = time.time()
    if filter_mode == "1d":
        from fbd_modular.filter_1d import fbd_filtering_chunk

        data_out_flat = fbd_filtering_chunk(
            data_chunk=data_chunk,
            tspacing=tspacing,
            lambda_fel=lambda_fel,
            n_times=n_times,
            crystal=crystal,
            runtime=runtime,
            print_freq_range=True,
            verbose_lut=True,
            padded_shift_slices=padded_shift_slices,
            padded_shift_direction=chicane_shift.field_direction,
        )
    else:
        from fbd_modular.filter_kspace_fftw_numba import fbd_filtering_chunk_kspace

        data_out_flat = fbd_filtering_chunk_kspace(
            data_chunk=data_chunk,
            tspacing=tspacing,
            lambda_fel=lambda_fel,
            nx=nx,
            ny=ny,
            dx=dx,
            dy=dy,
            crystal=crystal,
            kcfg=kcfg,
            runtime=runtime,
            padded_shift_slices=padded_shift_slices,
            padded_shift_direction=chicane_shift.field_direction,
        )

    dt_filter = time.time() - t0_filter
    print(f"[INFO] Filtering finished in {dt_filter:.2f} s ({dt_filter / 60:.2f} min)", flush=True)

    if chicane_shift.enabled:
        print(
            "[INFO] Chicane-delay field shift was applied before unpadding/cropping "
            "inside the filtering function",
            flush=True,
        )

    field_out = data_out_flat.reshape(nslice, nx, ny)
    print_memory_report(runtime.rank, prefix="after filtering")

    t0_save = time.time()
    ensure_parent_dir(output_h5)
    save_filtered_field_h5(
        output_path=output_h5,
        filtered_field=field_out,
        input_meta=meta,
    )
    dt_save = time.time() - t0_save
    print(f"[INFO] Saved filtered field in {dt_save:.2f} s")
    print(f"[SAVE] {output_h5}")

    dt_total = time.time() - t0_script
    print(f"[TOTAL SCRIPT TIME] {dt_total:.2f} s ({dt_total / 60:.2f} min)")


def main() -> None:
    t0_script = time.time()
    try:
        run_pipeline(t0_script)
    finally:
        print_peak_memory_report(0, prefix="total process lifetime")


if __name__ == "__main__":
    main()
