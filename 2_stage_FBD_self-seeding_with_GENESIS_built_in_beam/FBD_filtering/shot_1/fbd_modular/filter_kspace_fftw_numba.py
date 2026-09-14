from __future__ import annotations

import os
import numpy as np
from scipy.fft import fftfreq, fftshift, ifftshift
from scipy.constants import h, c, e

from .config import CrystalConfig, KSpaceFilterConfig, RuntimeConfig
from .padding import pad_time_axis, unpad_time_axis
from .chicane_delay import shift_and_unpad_time_axis
from .utils import print_memory_report

try:
    from numba import njit, prange
    NUMBA_AVAILABLE = True
except Exception:  # pragma: no cover
    NUMBA_AVAILABLE = False
    def njit(*args, **kwargs):
        def wrap(func):
            return func
        return wrap
    def prange(*args):
        return range(*args)

try:
    import pyfftw
    import pyfftw.interfaces.numpy_fft as fftw_npfft
    PYFFTW_AVAILABLE = True
except Exception:  # pragma: no cover
    pyfftw = None
    fftw_npfft = None
    PYFFTW_AVAILABLE = False
    from scipy.fft import fft as scipy_fft, fft2 as scipy_fft2, ifft as scipy_ifft, ifft2 as scipy_ifft2


# ------------------------------------------------------------
# helpers
# ------------------------------------------------------------
def make_k_grids(nx: int, ny: int, dx: float, dy: float):
    fx = np.fft.fftfreq(nx, d=dx)
    fy = np.fft.fftfreq(ny, d=dy)
    kx = 2.0 * np.pi * fx
    ky = 2.0 * np.pi * fy
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    return kx, ky, KX, KY


def infer_pitch_angle_from_kx(KX: np.ndarray, lambda_fel: float) -> np.ndarray:
    k0 = 2.0 * np.pi / float(lambda_fel)
    return KX / k0


def photon_frequency_offset_to_energy_offset_eV(frequency_hz: np.ndarray) -> np.ndarray:
    return (h / e) * frequency_hz


def pitch_angle_to_pitch_offset_urad(
    theta_pitch_rad: np.ndarray,
    pitch_sign: float = 1.0,
    pitch_zero_offset_urad: float = 0.0,
) -> np.ndarray:
    return pitch_sign * theta_pitch_rad * 1.0e6 + pitch_zero_offset_urad


def _lut_scalar(lut: dict, key: str):
    value = lut.get(key, None)
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return value.item()
        if value.size == 1:
            return value.reshape(-1)[0].item()
    return value


def _lut_hkl_tuple(lut: dict):
    value = _lut_scalar(lut, "hkl")
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        value = value.reshape(-1).tolist()
    if isinstance(value, str):
        cleaned = value.replace("(", "").replace(")", "").replace("[", "").replace("]", "")
        parts = [p.strip() for p in cleaned.replace(";", ",").split(",") if p.strip()]
        return tuple(int(p) for p in parts)
    try:
        return tuple(int(v) for v in value)
    except TypeError:
        return (int(value),)


def _format_lut_value(lut: dict, key: str) -> str:
    value = _lut_scalar(lut, key)
    if value is None:
        return "(missing)"
    if key == "hkl":
        return str(_lut_hkl_tuple(lut))
    if isinstance(value, float):
        return f"{value:.12e}"
    if isinstance(value, np.floating):
        return f"{float(value):.12e}"
    return str(value)


def _print_lut_metadata_report(lut: dict, rank: int) -> None:
    print(f"[{rank}] 2D LUT metadata report")
    for key in ["crystal_name", "hkl", "thickness_m", "E0_eV", "lambda_fel_m", "polarization"]:
        print(f"[{rank}]   {key} = {_format_lut_value(lut, key)}")


def _validate_pitch_2d_lut_metadata(
    lut: dict,
    crystal: CrystalConfig | None,
    lambda_fel: float | None,
    kcfg: KSpaceFilterConfig,
    rank: int,
) -> None:
    _print_lut_metadata_report(lut, rank)

    metadata_keys = ["crystal_name", "hkl", "thickness_m", "E0_eV", "lambda_fel_m", "polarization"]
    errors: list[str] = []
    missing = [key for key in metadata_keys if key not in lut]
    if missing:
        errors.append("missing metadata keys: " + ", ".join(missing))

    if crystal is not None:
        lut_crystal_name = _lut_scalar(lut, "crystal_name")
        if lut_crystal_name is not None:
            if str(lut_crystal_name).strip().lower() != str(crystal.crystal_name).strip().lower():
                errors.append(
                    "crystal_name mismatch: "
                    f"LUT={lut_crystal_name!r}, run={crystal.crystal_name!r}"
                )

        lut_hkl = _lut_hkl_tuple(lut)
        run_hkl = (int(crystal.h), int(crystal.k), int(crystal.l))
        if lut_hkl is not None and tuple(lut_hkl) != run_hkl:
            errors.append(f"hkl mismatch: LUT={lut_hkl}, run={run_hkl}")

        lut_thickness = _lut_scalar(lut, "thickness_m")
        if lut_thickness is not None:
            if not np.isclose(
                float(lut_thickness),
                float(crystal.d_crystal),
                rtol=float(kcfg.lut2d_thickness_rtol),
                atol=1.0e-15,
            ):
                errors.append(
                    "thickness_m mismatch: "
                    f"LUT={float(lut_thickness):.12e} m, run={float(crystal.d_crystal):.12e} m"
                )

    if lambda_fel is not None:
        lambda_fel = float(lambda_fel)
        lut_lambda = _lut_scalar(lut, "lambda_fel_m")
        if lut_lambda is not None:
            if not np.isclose(
                float(lut_lambda),
                lambda_fel,
                rtol=float(kcfg.lut2d_lambda_rtol),
                atol=0.0,
            ):
                errors.append(
                    "lambda_fel_m mismatch: "
                    f"LUT={float(lut_lambda):.12e} m, field={lambda_fel:.12e} m"
                )

        lut_e0 = _lut_scalar(lut, "E0_eV")
        if lut_e0 is not None:
            field_e0 = h * c / (lambda_fel * e)
            if not np.isclose(
                float(lut_e0),
                float(field_e0),
                rtol=float(kcfg.lut2d_lambda_rtol),
                atol=0.0,
            ):
                errors.append(
                    "E0_eV mismatch against field wavelength: "
                    f"LUT={float(lut_e0):.12e} eV, field={float(field_e0):.12e} eV"
                )

    if errors:
        message = "2D LUT metadata consistency check failed: " + "; ".join(errors)
        if bool(kcfg.lut2d_strict_metadata):
            raise ValueError(message)
        print(f"[{rank}] WARNING: {message}")
    else:
        print(f"[{rank}] 2D LUT metadata consistency check passed")


def load_pitch_2d_lut_npz(
    npz_path: str,
    crystal: CrystalConfig | None = None,
    lambda_fel: float | None = None,
    kcfg: KSpaceFilterConfig | None = None,
    runtime: RuntimeConfig = RuntimeConfig(),
) -> dict:
    if npz_path is None:
        raise ValueError("lut2d_npz_path is None")
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"2D LUT file not found: {npz_path}")

    arr = np.load(npz_path, allow_pickle=True)
    data = {k: arr[k] for k in arr.files}
    required = ["energy_offsets_eV", "pitch_offsets_urad", "T_complex_real", "T_complex_imag"]
    for key in required:
        if key not in data:
            raise KeyError(f"2D LUT npz missing required key: {key}")
    data["T_complex"] = data["T_complex_real"] + 1j * data["T_complex_imag"]

    if kcfg is not None:
        _validate_pitch_2d_lut_metadata(
            lut=data,
            crystal=crystal,
            lambda_fel=lambda_fel,
            kcfg=kcfg,
            rank=runtime.rank,
        )
    return data


def _fft_norm_scale(n0: int, n1: int, n2: int) -> float:
    return np.sqrt(float(n0 * n1 * n2))


def _get_fft_threads() -> int:
    env_keys = ["FBD_FFT_THREADS", "OMP_NUM_THREADS"]
    for key in env_keys:
        val = os.environ.get(key)
        if val:
            try:
                return max(1, int(val))
            except Exception:
                pass
    cpu = os.cpu_count() or 1
    return max(1, min(cpu, 8))


def _get_planner_effort() -> str:
    return os.environ.get("FBD_FFTW_PLANNER", "FFTW_MEASURE")

def _get_fft_backend_info(threads: int) -> dict:
    planner = _get_planner_effort()
    if PYFFTW_AVAILABLE:
        return {
            "backend_name": "pyFFTW",
            "backend_status": "pyFFTW backend active",
            "threads": threads,
            "planner": planner,
            "fallback_reason": None,
        }
    return {
        "backend_name": "scipy.fft",
        "backend_status": "scipy fallback active",
        "threads": 1,
        "planner": None,
        "fallback_reason": "pyfftw import unavailable",
    }


def print_fft_backend_report(rank: int, threads: int) -> None:
    info = _get_fft_backend_info(threads)
    print(f"[{rank}] {info['backend_status']}")
    if info["backend_name"] == "pyFFTW":
        print(f"[{rank}] FFT backend details: threads = {info['threads']}, planner = {info['planner']}")
    else:
        print(f"[{rank}] FFT backend details: using scipy.fft single-process fallback")
        print(f"[{rank}] scipy fallback reason: {info['fallback_reason']}")


def _fftn_pipeline_forward(E_txy: np.ndarray, threads: int) -> np.ndarray:
    if PYFFTW_AVAILABLE:
        norm = _fft_norm_scale(*E_txy.shape)
        E_txy_in = pyfftw.empty_aligned(E_txy.shape, dtype="complex128")
        E_txy_in[...] = E_txy
        E_tk = fftw_npfft.fft2(E_txy_in, axes=(1, 2), threads=threads, planner_effort=_get_planner_effort())
        E_fk = fftw_npfft.fft(E_tk, axis=0, threads=threads, planner_effort=_get_planner_effort())
        return fftshift(E_fk / norm, axes=(0,))

    E_tk = scipy_fft2(E_txy, axes=(1, 2), norm="ortho")
    return fftshift(scipy_fft(E_tk, axis=0, norm="ortho"), axes=(0,))


def _fftn_pipeline_inverse(E_fk_filt: np.ndarray, threads: int) -> np.ndarray:
    if PYFFTW_AVAILABLE:
        norm = _fft_norm_scale(*E_fk_filt.shape)
        E_fk_in = pyfftw.empty_aligned(E_fk_filt.shape, dtype="complex128")
        E_fk_in[...] = ifftshift(E_fk_filt, axes=(0,))
        E_tk = fftw_npfft.ifft(E_fk_in, axis=0, threads=threads, planner_effort=_get_planner_effort())
        E_txy = fftw_npfft.ifft2(E_tk, axes=(1, 2), threads=threads, planner_effort=_get_planner_effort())
        return E_txy * norm

    E_tk = scipy_ifft(ifftshift(E_fk_filt, axes=(0,)), axis=0, norm="ortho")
    return scipy_ifft2(E_tk, axes=(1, 2), norm="ortho")


@njit(cache=True)
def _searchsorted_clamped(xgrid: np.ndarray, x: float) -> int:
    n = xgrid.shape[0]
    if x <= xgrid[0]:
        return 0
    if x >= xgrid[n - 1]:
        return n - 2
    lo = 0
    hi = n - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xgrid[mid] <= x:
            lo = mid
        else:
            hi = mid
    return lo


@njit(cache=True, parallel=True)
def _build_filter_fx_bilinear_numba(
    freq_offset_eV: np.ndarray,
    pitch_offset_x_urad: np.ndarray,
    energy_grid_eV: np.ndarray,
    pitch_grid_urad: np.ndarray,
    T_real_2d: np.ndarray,
    T_imag_2d: np.ndarray,
    extrapolate_zero: bool,
):
    n_freq = freq_offset_eV.shape[0]
    nx = pitch_offset_x_urad.shape[0]
    nE = energy_grid_eV.shape[0]
    nP = pitch_grid_urad.shape[0]

    out_real = np.zeros((n_freq, nx), dtype=np.float64)
    out_imag = np.zeros((n_freq, nx), dtype=np.float64)

    for ix in prange(nx):
        p = pitch_offset_x_urad[ix]

        if extrapolate_zero and (p < pitch_grid_urad[0] or p > pitch_grid_urad[nP - 1]):
            continue

        ip = _searchsorted_clamped(pitch_grid_urad, p)
        p0 = pitch_grid_urad[ip]
        p1 = pitch_grid_urad[ip + 1]
        tp = 0.0 if p1 == p0 else (p - p0) / (p1 - p0)
        if tp < 0.0:
            tp = 0.0
        elif tp > 1.0:
            tp = 1.0

        for jf in range(n_freq):
            ee = freq_offset_eV[jf]
            if extrapolate_zero and (ee < energy_grid_eV[0] or ee > energy_grid_eV[nE - 1]):
                continue

            ie = _searchsorted_clamped(energy_grid_eV, ee)
            e0 = energy_grid_eV[ie]
            e1 = energy_grid_eV[ie + 1]
            te = 0.0 if e1 == e0 else (ee - e0) / (e1 - e0)
            if te < 0.0:
                te = 0.0
            elif te > 1.0:
                te = 1.0

            r00 = T_real_2d[ip, ie]
            r01 = T_real_2d[ip, ie + 1]
            r10 = T_real_2d[ip + 1, ie]
            r11 = T_real_2d[ip + 1, ie + 1]

            i00 = T_imag_2d[ip, ie]
            i01 = T_imag_2d[ip, ie + 1]
            i10 = T_imag_2d[ip + 1, ie]
            i11 = T_imag_2d[ip + 1, ie + 1]

            r0 = r00 * (1.0 - te) + r01 * te
            r1 = r10 * (1.0 - te) + r11 * te
            i0 = i00 * (1.0 - te) + i01 * te
            i1 = i10 * (1.0 - te) + i11 * te

            out_real[jf, ix] = r0 * (1.0 - tp) + r1 * tp
            out_imag[jf, ix] = i0 * (1.0 - tp) + i1 * tp

    return out_real + 1j * out_imag


def build_filter_from_2d_pitch_lut_fast(
    frequency: np.ndarray,
    theta_pitch: np.ndarray,
    kcfg: KSpaceFilterConfig,
    runtime: RuntimeConfig,
    crystal: CrystalConfig | None = None,
    lambda_fel: float | None = None,
):
    rank = runtime.rank
    lut = load_pitch_2d_lut_npz(
        kcfg.lut2d_npz_path,
        crystal=crystal,
        lambda_fel=lambda_fel,
        kcfg=kcfg,
        runtime=runtime,
    )

    energy_grid_eV = np.asarray(lut["energy_offsets_eV"], dtype=np.float64)
    pitch_grid_urad = np.asarray(lut["pitch_offsets_urad"], dtype=np.float64)
    T_lut_2d = np.asarray(lut["T_complex"], dtype=np.complex128)

    if T_lut_2d.shape != (len(pitch_grid_urad), len(energy_grid_eV)):
        raise ValueError(
            f"Inconsistent LUT shape: T_complex.shape={T_lut_2d.shape}, "
            f"len(pitch)={len(pitch_grid_urad)}, len(energy)={len(energy_grid_eV)}"
        )

    freq_offset_eV = photon_frequency_offset_to_energy_offset_eV(frequency)
    pitch_offset_x_urad = pitch_angle_to_pitch_offset_urad(
        theta_pitch_rad=theta_pitch[:, 0],
        pitch_sign=kcfg.pitch_sign,
        pitch_zero_offset_urad=kcfg.pitch_zero_offset_urad,
    )

    print(f"[{rank}] 2D LUT pitch range (urad) = {pitch_grid_urad.min():.3f} to {pitch_grid_urad.max():.3f}")
    print(f"[{rank}] requested signed pitch range (urad) = {pitch_offset_x_urad.min():.3f} to {pitch_offset_x_urad.max():.3f}")
    print(f"[{rank}] 2D LUT energy range (eV) = {energy_grid_eV.min():.6f} to {energy_grid_eV.max():.6f}")
    print(f"[{rank}] requested energy-offset range (eV) = {freq_offset_eV.min():.6f} to {freq_offset_eV.max():.6f}")
    print(f"[{rank}] numba available = {NUMBA_AVAILABLE}")

    T_fx = _build_filter_fx_bilinear_numba(
        freq_offset_eV=freq_offset_eV,
        pitch_offset_x_urad=pitch_offset_x_urad,
        energy_grid_eV=energy_grid_eV,
        pitch_grid_urad=pitch_grid_urad,
        T_real_2d=T_lut_2d.real,
        T_imag_2d=T_lut_2d.imag,
        extrapolate_zero=kcfg.lut2d_extrapolate_zero,
    )
    return T_fx, pitch_offset_x_urad


# ------------------------------------------------------------
# main filtering function
# ------------------------------------------------------------
def fbd_filtering_chunk_kspace(
    data_chunk: np.ndarray,
    tspacing: float,
    lambda_fel: float,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    crystal: CrystalConfig,
    kcfg: KSpaceFilterConfig = KSpaceFilterConfig(),
    runtime: RuntimeConfig = RuntimeConfig(),
    padded_shift_slices: float | None = None,
    padded_shift_direction: str = "forward",
):
    rank = runtime.rank
    threads = _get_fft_threads()

    if PYFFTW_AVAILABLE:
        pyfftw.interfaces.cache.enable()
        pyfftw.interfaces.cache.set_keepalive_time(60.0)

    data_pad, n_pad_before, original_slices = pad_time_axis(data_chunk, kcfg.n_times)
    numb_freq = data_pad.shape[0]
    frequency = fftshift(fftfreq(numb_freq, d=tspacing))

    _, _, KX, _ = make_k_grids(nx, ny, dx, dy)
    theta_pitch = infer_pitch_angle_from_kx(KX, lambda_fel)

    print(f"[{rank}] signed pitch-angle range (urad) = {theta_pitch.min() * 1e6:.3f} to {theta_pitch.max() * 1e6:.3f}")
    print(f"[{rank}] angular spread effect applied only in x-z plane (KX only; KY ignored for crystal pitch response)")
    print(f"[{rank}] k-space crystal response is taken from the 2D LUT; CrystalConfig is used for consistency checks")

    T_fx, pitch_offset_x_urad = build_filter_from_2d_pitch_lut_fast(
        frequency=frequency,
        theta_pitch=theta_pitch,
        kcfg=kcfg,
        runtime=runtime,
        crystal=crystal,
        lambda_fel=lambda_fel,
    )

    print(f"[{rank}] pitch-offset range used (urad) = {pitch_offset_x_urad.min():.3f} to {pitch_offset_x_urad.max():.3f}")

    E_txy = np.asarray(data_pad.reshape(numb_freq, nx, ny), dtype=np.complex128)
    print_fft_backend_report(rank, threads)
    E_fk = _fftn_pipeline_forward(E_txy, threads=threads)
    del E_txy, data_pad

    E_fk *= T_fx[:, :, None]
    del T_fx
    E_txy_filt = _fftn_pipeline_inverse(E_fk, threads=threads)
    del E_fk

    if padded_shift_slices is not None and abs(float(padded_shift_slices)) > 0.0:
        print(
            f"[{rank}] Applying chicane-delay field shift inside padded time window before unpadding",
            flush=True,
        )
        print(
            f"[{rank}] padded-window shift = {float(padded_shift_slices):.6f} slices, "
            f"physical direction = {padded_shift_direction}",
            flush=True,
        )
        print(
            f"[{rank}] using memory-bounded shifted unpad; "
            f"FBD_SHIFT_WORK_MB={os.environ.get('FBD_SHIFT_WORK_MB', '512')}",
            flush=True,
        )
        E_out = shift_and_unpad_time_axis(
            E_txy_filt,
            n_pad_before=n_pad_before,
            original_slices=original_slices,
            shift_slices=float(padded_shift_slices),
            direction=padded_shift_direction,
        )
    else:
        E_out = unpad_time_axis(E_txy_filt.reshape(numb_freq, nx * ny), n_pad_before, original_slices)
        E_out = E_out.reshape(original_slices, nx, ny)

    data_out_flat = E_out.reshape(original_slices, nx * ny)

    print_memory_report(rank, prefix="k-space filtering done")
    return data_out_flat
