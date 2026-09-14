from __future__ import annotations

from dataclasses import dataclass
import os
import re

import numpy as np
from scipy.constants import c


_FLOAT_PATTERN = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][-+]?\d+)?"
_CHICANE_PATTERN = re.compile(
    r"^\s*(?P<name>[A-Za-z_]\w*)\s*:\s*CHICANE\s*=\s*\{(?P<body>.*?)\}\s*;",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)
_DELAY_PATTERN = re.compile(
    rf"(?:^|[,\s])delay\s*=\s*(?P<delay>{_FLOAT_PATTERN})(?=\s*(?:,|\}}|$))",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ChicaneDelay:
    """Delay information parsed from a GENESIS lattice chicane element."""

    element_name: str
    delay_m: float
    delay_s: float
    lattice_path: str


def _parse_float(value: str) -> float:
    return float(str(value).replace("D", "E").replace("d", "e"))


def _strip_lattice_comments(text: str) -> str:
    """Remove common one-line comments while preserving lattice statements."""
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        # GENESIS lattice files commonly use # or ! for comments.  Keep text
        # before the marker so inline comments do not affect parsing.
        line = line.split("#", 1)[0]
        line = line.split("!", 1)[0]
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def read_chicane_delay_from_lattice(
    lattice_path: str,
    element_name: str | None = "C",
) -> ChicaneDelay:
    """Read the chicane delay from a GENESIS lattice file.

    The GENESIS chicane delay is stored as a length in meters.  The returned
    temporal delay is delay_m / c.
    """
    if lattice_path is None or str(lattice_path).strip() == "":
        raise ValueError("lattice_path must be a non-empty string")

    path = os.path.abspath(os.path.expanduser(str(lattice_path)))
    if not os.path.exists(path):
        raise FileNotFoundError(f"Chicane lattice file not found: {path}")

    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        text = _strip_lattice_comments(handle.read())

    matches = list(_CHICANE_PATTERN.finditer(text))
    if not matches:
        raise ValueError(f"No CHICANE element found in lattice file: {path}")

    requested = None if element_name is None else str(element_name).strip()
    candidates = []
    for match in matches:
        name = match.group("name")
        body = match.group("body")
        if requested and name.lower() != requested.lower():
            continue
        delay_match = _DELAY_PATTERN.search(body)
        if delay_match is None:
            raise ValueError(f"CHICANE element {name!r} has no delay field in {path}")
        delay_m = _parse_float(delay_match.group("delay"))
        candidates.append(ChicaneDelay(name, delay_m, delay_m / c, path))

    if not candidates:
        available = ", ".join(match.group("name") for match in matches)
        raise ValueError(
            f"No matching CHICANE element found for element_name={element_name!r}. "
            f"Available chicane elements: {available}"
        )

    if requested is None and len(candidates) > 1:
        names = ", ".join(candidate.element_name for candidate in candidates)
        raise ValueError(
            "Multiple CHICANE elements found. Set CHICANE_ELEMENT_NAME explicitly. "
            f"Available chicane elements: {names}"
        )

    return candidates[0]


def _validate_shift_inputs(
    data: np.ndarray,
    shift_slices: float,
    direction: str,
) -> tuple[np.ndarray, float, str, float]:
    arr = np.asarray(data)
    if arr.ndim < 1:
        raise ValueError("data must have at least one dimension")

    n = arr.shape[0]
    if n <= 0:
        raise ValueError("data must have a non-empty time axis")

    shift = float(shift_slices)
    if not np.isfinite(shift):
        raise ValueError(f"shift_slices must be finite, got {shift_slices!r}")
    if shift < 0.0:
        raise ValueError(f"shift_slices must be non-negative, got {shift_slices!r}")

    direction_key = str(direction).strip().lower()
    if direction_key not in {"forward", "backward"}:
        raise ValueError("direction must be 'forward' or 'backward'")

    # Important convention:
    # The direction label describes physical field-profile motion in the
    # GENESIS simulation window, not the sign of the slice-index operation.
    # In the PAL/GENESIS chicane workflow, a forward field shift is observed as
    # motion toward higher slice indices.
    source_offset = -shift if direction_key == "forward" else shift
    return arr, shift, direction_key, source_offset


def _get_shift_work_mb(max_work_mb: float | None = None) -> float:
    if max_work_mb is not None:
        value = float(max_work_mb)
    else:
        value = float(os.environ.get("FBD_SHIFT_WORK_MB", "512"))
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"FBD_SHIFT_WORK_MB must be positive and finite, got {value!r}")
    return value


def _compute_column_chunk(n_rows: int, n_cols: int, itemsize: int, max_work_mb: float) -> int:
    # The interpolation uses advanced-index source copies and multiply results.
    # Use a conservative factor so temporary arrays remain bounded.
    work_bytes = max_work_mb * 1024.0 * 1024.0
    bytes_per_col = max(1, n_rows) * max(1, itemsize) * 4.0
    chunk = int(work_bytes // bytes_per_col)
    return max(1, min(n_cols, chunk))


def _interpolate_time_window_zero_fill(
    data: np.ndarray,
    output_padded_start: int,
    n_output: int,
    source_offset: float,
    max_work_mb: float | None = None,
) -> np.ndarray:
    """Sample a shifted time window without constructing the full shifted array."""
    arr = np.asarray(data)
    n_input = arr.shape[0]
    if n_output < 0:
        raise ValueError(f"n_output must be non-negative, got {n_output}")
    if output_padded_start < 0 or output_padded_start + n_output > n_input:
        raise ValueError(
            "Requested output window is outside the input time axis: "
            f"start={output_padded_start}, n_output={n_output}, n_input={n_input}"
        )
    if n_output == 0:
        return np.empty((0,) + arr.shape[1:], dtype=arr.dtype)

    flat = arr.reshape(n_input, -1)
    n_cols = flat.shape[1]
    out = np.zeros((n_output, n_cols), dtype=arr.dtype)

    dest_pos = float(output_padded_start) + np.arange(n_output, dtype=np.float64)
    source_pos = dest_pos + float(source_offset)
    idx0 = np.floor(source_pos).astype(np.int64)
    frac = source_pos - idx0
    idx1 = idx0 + 1

    valid0 = (idx0 >= 0) & (idx0 < n_input)
    valid1 = (idx1 >= 0) & (idx1 < n_input)

    max_work_mb_value = _get_shift_work_mb(max_work_mb)
    chunk_cols = _compute_column_chunk(
        n_rows=n_output,
        n_cols=n_cols,
        itemsize=arr.dtype.itemsize,
        max_work_mb=max_work_mb_value,
    )

    if np.any(valid0):
        rows0 = np.nonzero(valid0)[0]
        idx0_valid = idx0[rows0]
        w0 = (1.0 - frac[rows0]).astype(np.float64, copy=False)
        for col0 in range(0, n_cols, chunk_cols):
            col1 = min(n_cols, col0 + chunk_cols)
            out[rows0, col0:col1] += w0[:, None] * flat[idx0_valid, col0:col1]

    if np.any(valid1):
        rows1 = np.nonzero(valid1)[0]
        idx1_valid = idx1[rows1]
        w1 = frac[rows1].astype(np.float64, copy=False)
        for col0 in range(0, n_cols, chunk_cols):
            col1 = min(n_cols, col0 + chunk_cols)
            out[rows1, col0:col1] += w1[:, None] * flat[idx1_valid, col0:col1]

    return out.reshape((n_output,) + arr.shape[1:])


def shift_field_along_time(
    data: np.ndarray,
    shift_slices: float,
    direction: str = "forward",
    max_work_mb: float | None = None,
) -> np.ndarray:
    """Shift a field array along axis 0 with zero fill, not circular wrap.

    The direction label is the physical field motion.  A forward field shift is
    implemented as output[i] = input[i - shift_slices], which moves the sampled
    profile toward higher slice indices in the PAL/GENESIS convention.
    """
    arr, _, _, source_offset = _validate_shift_inputs(data, shift_slices, direction)
    if abs(source_offset) < 1.0e-15:
        return arr.copy()

    return _interpolate_time_window_zero_fill(
        data=arr,
        output_padded_start=0,
        n_output=arr.shape[0],
        source_offset=source_offset,
        max_work_mb=max_work_mb,
    )


def shift_and_unpad_time_axis(
    data: np.ndarray,
    n_pad_before: int,
    original_slices: int,
    shift_slices: float,
    direction: str = "forward",
    max_work_mb: float | None = None,
) -> np.ndarray:
    """Apply a time shift in the padded array and return only the unpadded window.

    This avoids constructing the full shifted padded array.  It is used for
    large GENESIS fields where a full shifted padded copy and the interpolation
    temporary arrays can require tens of GB of additional memory.
    """
    arr, _, _, source_offset = _validate_shift_inputs(data, shift_slices, direction)
    n_pad_before = int(n_pad_before)
    original_slices = int(original_slices)
    if original_slices < 0:
        raise ValueError(f"original_slices must be non-negative, got {original_slices}")
    if n_pad_before < 0 or n_pad_before + original_slices > arr.shape[0]:
        raise ValueError(
            "Invalid unpadding window: "
            f"n_pad_before={n_pad_before}, original_slices={original_slices}, "
            f"n_input={arr.shape[0]}"
        )
    if abs(source_offset) < 1.0e-15:
        return arr[n_pad_before:n_pad_before + original_slices].copy()

    return _interpolate_time_window_zero_fill(
        data=arr,
        output_padded_start=n_pad_before,
        n_output=original_slices,
        source_offset=source_offset,
        max_work_mb=max_work_mb,
    )


# Backward-compatible alias for earlier package builds.
extract_shifted_window_from_padded = shift_and_unpad_time_axis


def apply_chicane_delay_shift(
    data: np.ndarray,
    tspacing: float,
    chicane_delay: ChicaneDelay,
    direction: str = "forward",
    max_work_mb: float | None = None,
) -> tuple[np.ndarray, float]:
    """Apply a chicane-delay field shift and return (shifted_data, shift_slices)."""
    tspacing = float(tspacing)
    if not np.isfinite(tspacing) or tspacing <= 0.0:
        raise ValueError(f"tspacing must be positive and finite, got {tspacing!r}")

    shift_slices = float(chicane_delay.delay_s) / tspacing
    shifted = shift_field_along_time(
        data,
        shift_slices=shift_slices,
        direction=direction,
        max_work_mb=max_work_mb,
    )
    return shifted, shift_slices
