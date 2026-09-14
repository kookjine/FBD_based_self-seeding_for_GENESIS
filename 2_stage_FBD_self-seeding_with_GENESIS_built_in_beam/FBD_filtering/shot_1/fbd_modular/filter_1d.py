from __future__ import annotations

import os

import numpy as np
from scipy.fft import fft, fftfreq, ifft, fftshift, ifftshift

from .config import CrystalConfig, RuntimeConfig
from .crystal_lut import crystalpy_transmission_from_internal_lut
from .utils import print_memory_report
from .padding import pad_time_axis, unpad_time_axis
from .chicane_delay import shift_and_unpad_time_axis

def build_frequency_grid(n_points: int, tspacing: float) -> np.ndarray:
    return fftshift(fftfreq(n_points, d=tspacing))


def fbd_filtering_chunk(
    data_chunk: np.ndarray,
    tspacing: float,
    lambda_fel: float,
    n_times: int,
    crystal: CrystalConfig,
    runtime: RuntimeConfig = RuntimeConfig(),
    print_freq_range: bool = False,
    verbose_lut: bool = True,
    padded_shift_slices: float | None = None,
    padded_shift_direction: str = "forward",
) -> np.ndarray:
    rank = runtime.rank
    comm = runtime.comm

    numb_slices, chunk_size = data_chunk.shape
    data_pad, n_pad_before, original_slices = pad_time_axis(data_chunk, n_times)
    numb_freq = data_pad.shape[0]
    frequency = build_frequency_grid(numb_freq, tspacing)

    if print_freq_range:
        print(f"[{rank}] FFT frequency range = {frequency[0]:.6e} ~ {frequency[-1]:.6e} Hz")
        print(f"[{rank}] Internal LUT range   = {crystal.lut_fmin:.6e} ~ {crystal.lut_fmax:.6e} Hz")
        print(f"[{rank}] Crystal = {crystal.crystal_name}, hkl = ({crystal.h}{crystal.k}{crystal.l})")

    data_fft = fftshift(fft(data_pad, axis=0, norm="ortho"), axes=(0,))
    del data_pad

    T_1d = crystalpy_transmission_from_internal_lut(
        frequency=frequency,
        lambda_fel=lambda_fel,
        d_crystal=crystal.d_crystal,
        fmin=crystal.lut_fmin,
        fmax=crystal.lut_fmax,
        n_coarse=crystal.lut_n_coarse,
        crystal_name=crystal.crystal_name,
        h=crystal.h,
        k=crystal.k,
        l=crystal.l,
        extrapolate_zero=crystal.extrapolate_zero,
        comm=comm,
        rank=rank,
        verbose=verbose_lut,
    )

    amp = np.abs(T_1d)
    print(f"[{rank}] Internal LUT max |R00| = {amp.max():.6e}, mean |R00| = {amp.mean():.6e}")
    if amp.max() > 1.0001:
        idx = int(np.argmax(amp))
        print(f"[{rank}] WARNING: |R00| > 1 at frequency index {idx}, value = {amp[idx]:.6e}")

    data_fft *= T_1d.reshape(numb_freq, 1)
    data_fft = ifftshift(data_fft, axes=(0,))
    data_ifft = ifft(data_fft, axis=0, norm="ortho")
    del data_fft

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
        data_out = shift_and_unpad_time_axis(
            data_ifft,
            n_pad_before=n_pad_before,
            original_slices=original_slices,
            shift_slices=float(padded_shift_slices),
            direction=padded_shift_direction,
        )
    else:
        data_out = unpad_time_axis(data_ifft, n_pad_before, original_slices)
    print_memory_report(rank, prefix="Filtering done")
    return data_out
