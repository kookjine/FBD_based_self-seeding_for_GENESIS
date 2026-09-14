from __future__ import annotations

import numpy as np


def validate_time_padding_factor(n_times: int) -> int:
    """
    Validate the time-axis padding multiplier used by the asymmetric convention.

    The convention pads n_times/2 blocks before the pulse and n_times/2 - 1
    blocks after the pulse. This gives exactly n_times total blocks only for
    even n_times values.
    """
    if isinstance(n_times, bool):
        raise TypeError("n_times must be an integer, not bool")
    try:
        n_times_int = int(n_times)
    except Exception as exc:
        raise TypeError(f"n_times must be an integer, got {n_times!r}") from exc

    if n_times_int != n_times:
        raise ValueError(f"n_times must be an integer, got {n_times!r}")
    if n_times_int < 2:
        raise ValueError("n_times must be an even integer >= 2")
    if n_times_int % 2 != 0:
        raise ValueError(
            "n_times must be even for the current asymmetric padding convention; "
            f"got n_times={n_times_int}"
        )
    return n_times_int


def pad_time_axis(data_chunk: np.ndarray, n_times: int):
    """
    Zero-pad the time axis using the original asymmetric convention.

    Parameters
    ----------
    data_chunk : np.ndarray
        Shape (nslice, chunk_size), complex field flattened over transverse plane.
    n_times : int
        Even padding multiplier. The padded output has n_times * nslice rows.

    Returns
    -------
    padded : np.ndarray
        Zero-padded field.
    n_pad_before : int
        Number of prepended slices.
    numb_slices : int
        Original number of slices.
    """
    n_times = validate_time_padding_factor(n_times)

    if data_chunk.ndim != 2:
        raise ValueError(f"data_chunk must be a 2D array, got shape={data_chunk.shape}")

    numb_slices, chunk_size = data_chunk.shape
    if numb_slices <= 0 or chunk_size <= 0:
        raise ValueError(f"data_chunk must be non-empty, got shape={data_chunk.shape}")

    n_pad_before = (n_times // 2) * numb_slices
    n_pad_after = (n_times // 2 - 1) * numb_slices

    dtype = np.result_type(data_chunk.dtype, np.complex128)
    data_work = np.asarray(data_chunk, dtype=dtype)
    padding_before = np.zeros((n_pad_before, chunk_size), dtype=dtype)
    padding_after = np.zeros((n_pad_after, chunk_size), dtype=dtype)
    padded = np.concatenate((padding_before, data_work, padding_after), axis=0)

    expected_rows = n_times * numb_slices
    if padded.shape[0] != expected_rows:
        raise RuntimeError(
            f"Internal padding error: expected {expected_rows} rows, got {padded.shape[0]}"
        )
    return padded, n_pad_before, numb_slices


def unpad_time_axis(data_pad: np.ndarray, n_pad_before: int, numb_slices: int):
    """Return the original time window from a padded array."""
    n_pad_before = int(n_pad_before)
    numb_slices = int(numb_slices)
    if n_pad_before < 0:
        raise ValueError(f"n_pad_before must be non-negative, got {n_pad_before}")
    if numb_slices <= 0:
        raise ValueError(f"numb_slices must be positive, got {numb_slices}")
    n_stop = n_pad_before + numb_slices
    if n_stop > data_pad.shape[0]:
        raise ValueError(
            f"Unpad window [{n_pad_before}, {n_stop}) exceeds data_pad length {data_pad.shape[0]}"
        )
    return data_pad[n_pad_before:n_stop, :]
