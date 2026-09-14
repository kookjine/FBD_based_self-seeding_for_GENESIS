from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CrystalConfig:
    crystal_name: str = "Diamond"
    h: int = 2
    k: int = 2
    l: int = 0
    d_crystal: float = 100.0e-6

    # Internal 1D LUT settings
    lut_fmin: float = -5.0e15
    lut_fmax: float = 5.0e15
    lut_n_coarse: int = 4001
    extrapolate_zero: bool = False


@dataclass(frozen=True)
class KSpaceFilterConfig:
    n_times: int = 4

    # 2D pitch LUT only
    lut2d_npz_path: str = "./lut2d_pitch_output/crystalpy_2d_complex_lut_pitch_sigma.npz"
    lut2d_extrapolate_zero: bool = True

    # Metadata consistency checks for the 2D LUT.
    lut2d_strict_metadata: bool = True
    lut2d_lambda_rtol: float = 1.0e-6
    lut2d_thickness_rtol: float = 1.0e-9

    # PAL-XFEL pitch convention calibration
    pitch_sign: float = 1.0
    pitch_zero_offset_urad: float = 0.0

    print_freq_range: bool = True


@dataclass(frozen=True)
class ChicaneShiftConfig:
    enabled: bool = True
    lattice_path: str = "/home4/pal/kmoon/GENESIS/built_in_tests/SS_scanning_delay/delay_26fs/SS_chicane_passing/shot_1/built_in_5keV.lat"
    element_name: str | None = "C"
    # Physical field-profile direction in the GENESIS simulation window.
    # This is not the sign of the slice-index operation.
    field_direction: str = "forward"


@dataclass(frozen=True)
class RuntimeConfig:
    rank: int = 0
    comm: object | None = None
