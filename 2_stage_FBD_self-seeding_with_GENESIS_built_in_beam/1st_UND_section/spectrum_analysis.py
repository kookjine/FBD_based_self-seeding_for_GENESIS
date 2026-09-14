import os
import glob
import h5py
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, peak_widths
from scipy.optimize import curve_fit


# ============================================================
# User settings
# ============================================================
base_dir = "/home4/pal/kmoon/GENESIS/built_in_tests/SS_10keV_36fs/without_chirp/1st_UND_section"
shots = range(1, 101)   # shot_1 ~ shot_60
rootname = "built_in_10keV.out.h5"

# Which longitudinal position to use for the spectrum
# -1 means the last z-slice (exit of undulator)
Nz_index = -1

# Plot options
xlim_keV = (9.980, 10.020)       # Set None to auto
ylim = (0, None)
save_name = "average_spectrum.png"

# ROI width for Delta W / Delta E calculation
# ROI center is automatically set to the Gaussian-fit center of mean spectrum
ROI_WIDTH_eV = 0.5   # e.g. 0.5 eV = x0_mean ± 0.25 eV

# Spike detection parameters
SPIKE_HEIGHT_FRAC = 0.1
SPIKE_PROMINENCE_FRAC = 0.01
SPIKE_MIN_DISTANCE_FRAC = 0.00001
SPIKE_WIDTH_REL_HEIGHT = 0.5   # 0.5 -> FWHM

# Gaussian fit options
GAUSSIAN_FIT_USE_ROI = True
GAUSSIAN_DENSE_FACTOR = 8


# ============================================================
# Utilities
# ============================================================
def find_shot_file(base, i, rootname="built_in_3keV.out.h5"):
    patterns = [
        f"{base}/shot_{i}/latter/outputs/{rootname}",
        f"{base}/shot_{i}/latter/{rootname}",
        f"{base}/shot_{i}/outputs/{rootname}",
        f"{base}/shot_{i}/{rootname}",
    ]

    files = []
    for p in patterns:
        files += glob.glob(p, recursive=True)

    if not files:
        return None

    files.sort(key=os.path.getmtime, reverse=True)
    return files[0]


def get_dataset(h5, path_candidates):
    for p in path_candidates:
        if p in h5:
            return h5[p][()]
    raise KeyError(f"None of these dataset paths were found: {path_candidates}")


def compute_spectrum_from_file(h5file, Nz_index=-1):
    """
    Compute far-field spectrum at a selected z index.

    Returns
    -------
    freq_eV : 1D ndarray
        Photon energy axis [eV]
    spec_uJ_per_eV : 1D ndarray
        Spectrum normalized to [uJ/eV]
    """
    with h5py.File(h5file, "r") as h5:
        freq = np.array(get_dataset(h5, [
            "Global/frequency",
            "/Global/frequency",
        ])).astype(float).ravel()

        intensity_far = np.array(get_dataset(h5, [
            "Field/intensity-farfield",
            "/Field/intensity-farfield",
        ])).astype(float)

        phase_far = np.array(get_dataset(h5, [
            "Field/phase-farfield",
            "/Field/phase-farfield",
        ])).astype(float)

        field_energy = np.array(get_dataset(h5, [
            "Field/Global/energy",
            "/Field/Global/energy",
        ])).astype(float).ravel()

    if intensity_far.ndim != 2 or phase_far.ndim != 2:
        raise ValueError(
            f"Unexpected dataset dimensions in {h5file}: "
            f"intensity={intensity_far.shape}, phase={phase_far.shape}"
        )

    nz = intensity_far.shape[0]
    idx = Nz_index if Nz_index >= 0 else nz + Nz_index
    if idx < 0 or idx >= nz:
        raise IndexError(f"Nz_index={Nz_index} is out of range for nz={nz}")

    sig = intensity_far[idx, :]
    phi = phase_far[idx, :]
    energy_uJ = field_energy[idx] * 1e6   # [uJ]

    signal = np.sqrt(np.maximum(sig, 0.0)) * np.exp(1j * phi)
    spec = np.abs(np.fft.fftshift(np.fft.fft(signal)))**2

    df = float(freq[1] - freq[0])
    spec_sum = np.sum(spec)
    if spec_sum <= 0:
        raise ValueError(f"Spectrum sum is non-positive in {h5file}")

    norm = energy_uJ / spec_sum / df
    spec = spec * norm   # [uJ/eV]

    return freq, spec


def width_at_fraction(x, y, fraction=0.5):
    """
    Width at y = fraction * ymax around the global maximum.
    Linear interpolation is used for left/right crossings.
    """
    x = np.asarray(x)
    y = np.asarray(y)

    if len(x) != len(y):
        raise ValueError("x and y must have the same length")

    if np.all(~np.isfinite(y)) or np.nanmax(y) <= 0:
        return np.nan, np.nan, np.nan, np.nan

    imax = np.nanargmax(y)
    ymax = y[imax]
    level = fraction * ymax

    # Left crossing
    i = imax
    while i > 0 and y[i] >= level:
        i -= 1

    if i == imax:
        x_left = x[imax]
    else:
        x1, y1 = x[i], y[i]
        x2, y2 = x[i + 1], y[i + 1]
        if y2 == y1:
            x_left = x1
        else:
            x_left = x1 + (level - y1) * (x2 - x1) / (y2 - y1)

    # Right crossing
    i = imax
    while i < len(y) - 1 and y[i] >= level:
        i += 1

    if i == imax:
        x_right = x[imax]
    else:
        x1, y1 = x[i - 1], y[i - 1]
        x2, y2 = x[i], y[i]
        if y2 == y1:
            x_right = x2
        else:
            x_right = x1 + (level - y1) * (x2 - x1) / (y2 - y1)

    width = x_right - x_left
    return x_left, x_right, width, level


def gaussian(x, A, x0, sigma, offset):
    return A * np.exp(-0.5 * ((x - x0) / sigma) ** 2) + offset


def fit_gaussian_curve(x, y, use_roi=True, xlim_keV=None, dense_factor=8):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = np.isfinite(x) & np.isfinite(y)
    if use_roi and xlim_keV is not None:
        x_min_eV = xlim_keV[0] * 1e3
        x_max_eV = xlim_keV[1] * 1e3
        mask &= (x >= x_min_eV) & (x <= x_max_eV)

    x_fit = x[mask]
    y_fit = y[mask]

    if len(x_fit) < 5:
        raise ValueError("Not enough finite points for Gaussian fitting")

    y_max = np.max(y_fit)
    y_min = np.min(y_fit)
    x_peak = x_fit[np.argmax(y_fit)]
    amplitude0 = max(y_max - y_min, 1e-12)
    offset0 = max(y_min, 0.0)

    weight_sum = np.sum(np.maximum(y_fit - offset0, 0.0))
    if weight_sum <= 0:
        sigma0 = max((x_fit[-1] - x_fit[0]) / 10.0, 1e-6)
    else:
        variance0 = np.sum(np.maximum(y_fit - offset0, 0.0) * (x_fit - x_peak) ** 2) / weight_sum
        sigma0 = max(np.sqrt(max(variance0, 0.0)), 1e-6)

    x_span = max(x_fit[-1] - x_fit[0], 1e-6)
    lower_bounds = [0.0, x_fit[0], 1e-6, 0.0]
    upper_bounds = [np.inf, x_fit[-1], x_span, np.inf]

    popt, _ = curve_fit(
        gaussian,
        x_fit,
        y_fit,
        p0=[amplitude0, x_peak, sigma0, offset0],
        bounds=(lower_bounds, upper_bounds),
        maxfev=50000,
    )

    x_dense = np.linspace(x_fit[0], x_fit[-1], dense_factor * len(x_fit))
    y_dense = gaussian(x_dense, *popt)
    y_dense = np.clip(y_dense, 0.0, None)

    return x_dense, y_dense, popt


def analyze_spikes_single_shot(x, y,
                               height_frac=0.10,
                               prominence_frac=0.05,
                               min_distance_frac=0.004,
                               width_rel_height=0.5):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]

    if len(x) < 5 or np.max(y) <= 0:
        return {
            "peaks": np.array([], dtype=int),
            "peak_x": np.array([]),
            "peak_y": np.array([]),
            "n_spikes": 0,
            "widths_idx": np.array([]),
            "widths_eV": np.array([]),
            "width_mean": np.nan,
            "width_std": np.nan,
            "left_ips": np.array([]),
            "right_ips": np.array([]),
            "width_heights": np.array([]),
            "spacings_eV": np.array([]),
            "spacing_mean": np.nan,
            "spacing_std": np.nan,
        }

    ymax = np.max(y)
    min_distance = max(1, int(min_distance_frac * len(y)))

    peaks, props = find_peaks(
        y,
        height=height_frac * ymax,
        prominence=prominence_frac * ymax,
        distance=min_distance,
    )

    if len(peaks) == 0:
        return {
            "peaks": np.array([], dtype=int),
            "peak_x": np.array([]),
            "peak_y": np.array([]),
            "n_spikes": 0,
            "widths_idx": np.array([]),
            "widths_eV": np.array([]),
            "width_mean": np.nan,
            "width_std": np.nan,
            "left_ips": np.array([]),
            "right_ips": np.array([]),
            "width_heights": np.array([]),
            "spacings_eV": np.array([]),
            "spacing_mean": np.nan,
            "spacing_std": np.nan,
        }

    widths_idx, width_heights, left_ips, right_ips = peak_widths(
        y, peaks, rel_height=width_rel_height
    )

    dx = np.mean(np.diff(x))
    widths_eV = widths_idx * dx
    peak_x = x[peaks]
    spacings_eV = np.diff(peak_x) if len(peak_x) > 1 else np.array([])

    return {
        "peaks": peaks,
        "peak_x": peak_x,
        "peak_y": y[peaks],
        "n_spikes": len(peaks),
        "widths_idx": widths_idx,
        "widths_eV": widths_eV,
        "width_mean": np.mean(widths_eV) if len(widths_eV) > 0 else np.nan,
        "width_std": np.std(widths_eV) if len(widths_eV) > 0 else np.nan,
        "left_ips": left_ips,
        "right_ips": right_ips,
        "width_heights": width_heights,
        "spacings_eV": spacings_eV,
        "spacing_mean": np.mean(spacings_eV) if len(spacings_eV) > 0 else np.nan,
        "spacing_std": np.std(spacings_eV) if len(spacings_eV) > 0 else np.nan,
    }


def compute_deltaW_over_deltaE(freq_eV, spectrum_uJ_per_eV, center_eV, width_eV):
    """
    Compute DeltaW / DeltaE in ROI centered at center_eV.

    Parameters
    ----------
    freq_eV : ndarray
        Photon energy axis [eV]
    spectrum_uJ_per_eV : ndarray
        Spectrum [uJ/eV]
    center_eV : float
        ROI center [eV]
    width_eV : float
        ROI total width [eV]

    Returns
    -------
    deltaW_uJ : float
    deltaE_eV : float
    ratio_uJ_per_eV : float
    left_eV : float
    right_eV : float
    """
    half_width = width_eV / 2.0
    left_eV = center_eV - half_width
    right_eV = center_eV + half_width

    mask = (freq_eV >= left_eV) & (freq_eV <= right_eV)
    if np.sum(mask) < 2:
        return np.nan, np.nan, np.nan, left_eV, right_eV

    x = freq_eV[mask]
    y = spectrum_uJ_per_eV[mask]

    deltaW_uJ = np.trapz(y, x)
    deltaE_eV = width_eV

    if deltaE_eV <= 0:
        return np.nan, np.nan, np.nan, left_eV, right_eV

    return deltaW_uJ, deltaE_eV, deltaW_uJ / deltaE_eV, left_eV, right_eV


# ============================================================
# Main
# ============================================================
def main():
    freq_all = []
    spec_all = []
    used_shots = []

    for i in shots:
        f = find_shot_file(base_dir, i, rootname=rootname)
        if f is None:
            print(f"[WARN] shot_{i}: file not found")
            continue

        try:
            freq, spec = compute_spectrum_from_file(f, Nz_index=Nz_index)
            freq_all.append(freq)
            spec_all.append(spec)
            used_shots.append(i)
            print(f"[OK] shot_{i} loaded: {f}")
        except Exception as e:
            print(f"[WARN] shot_{i}: failed to read spectrum -> {e}")

    if len(spec_all) == 0:
        raise RuntimeError("No valid shots were loaded.")

    freq_ref = freq_all[0]
    for i, freq in zip(used_shots, freq_all):
        if len(freq) != len(freq_ref) or not np.allclose(freq, freq_ref, rtol=0.0, atol=0.0):
            raise ValueError(
                f"Frequency grid mismatch found at shot_{i}. "
                "All shots must share the exact same frequency grid."
            )

    spec_stack = np.vstack(spec_all)

    mean_spec = np.nanmean(spec_stack, axis=0)
    std_spec = np.nanstd(spec_stack, axis=0)

    lower = np.maximum(mean_spec - std_spec, 0.0)
    upper = mean_spec + std_spec

    # --------------------------------------------------------
    # Gaussian fits
    # --------------------------------------------------------
    fit_x_mean, fit_y_mean, popt_mean = fit_gaussian_curve(
        freq_ref,
        mean_spec,
        use_roi=GAUSSIAN_FIT_USE_ROI,
        xlim_keV=xlim_keV,
        dense_factor=GAUSSIAN_DENSE_FACTOR,
    )
    _, _, fit_fwhm_eV, _ = width_at_fraction(fit_x_mean, fit_y_mean, fraction=0.5)
    A_mean, x0_mean, sigma_mean, offset_mean = popt_mean

    fit_x_upper, fit_y_upper, popt_upper = fit_gaussian_curve(
        freq_ref,
        upper,
        use_roi=GAUSSIAN_FIT_USE_ROI,
        xlim_keV=xlim_keV,
        dense_factor=GAUSSIAN_DENSE_FACTOR,
    )
    A_upper, x0_upper, sigma_upper, offset_upper = popt_upper

    # stability = 1 - std/mean, using fitted Gaussian peak amplitude
    mean_peak_fit = max(A_mean, 0.0)
    std_peak_fit = max(A_upper - A_mean, 0.0)

    if mean_peak_fit > 0:
        stability_metric = 1.0 - (std_peak_fit / mean_peak_fit)
    else:
        stability_metric = np.nan

    # --------------------------------------------------------
    # Delta W / Delta E in ROI centered at mean Gaussian-fit center
    # --------------------------------------------------------
    deltaW_uJ_mean_spec, deltaE_eV, deltaW_over_deltaE_mean_spec, roi_left_eV, roi_right_eV = compute_deltaW_over_deltaE(
        freq_ref,
        mean_spec,
        center_eV=x0_mean,
        width_eV=ROI_WIDTH_eV,
    )

    # Shot-by-shot Delta W / Delta E using the SAME ROI center from mean-spectrum fit
    deltaW_over_deltaE_shots = []
    deltaW_shots = []

    for spec in spec_stack:
        dW_i, dE_i, ratio_i, _, _ = compute_deltaW_over_deltaE(
            freq_ref,
            spec,
            center_eV=x0_mean,
            width_eV=ROI_WIDTH_eV,
        )
        if np.isfinite(ratio_i):
            deltaW_over_deltaE_shots.append(ratio_i)
        if np.isfinite(dW_i):
            deltaW_shots.append(dW_i)

    deltaW_over_deltaE_shots = np.asarray(deltaW_over_deltaE_shots, dtype=float)
    deltaW_shots = np.asarray(deltaW_shots, dtype=float)

    if len(deltaW_over_deltaE_shots) > 0:
        deltaW_over_deltaE_shot_mean = np.mean(deltaW_over_deltaE_shots)
        deltaW_over_deltaE_shot_std = np.std(deltaW_over_deltaE_shots)
        if deltaW_over_deltaE_shot_mean != 0:
            deltaW_over_deltaE_shot_rel_std = deltaW_over_deltaE_shot_std / deltaW_over_deltaE_shot_mean
        else:
            deltaW_over_deltaE_shot_rel_std = np.nan
    else:
        deltaW_over_deltaE_shot_mean = np.nan
        deltaW_over_deltaE_shot_std = np.nan
        deltaW_over_deltaE_shot_rel_std = np.nan

    if len(deltaW_shots) > 0:
        deltaW_shot_mean = np.mean(deltaW_shots)
        deltaW_shot_std = np.std(deltaW_shots)
    else:
        deltaW_shot_mean = np.nan
        deltaW_shot_std = np.nan

    # Per-shot spike statistics
    all_spike_widths = []
    all_spike_spacings = []
    spike_count_per_shot = []

    for spec in spec_stack:
        spike = analyze_spikes_single_shot(
            freq_ref,
            spec,
            height_frac=SPIKE_HEIGHT_FRAC,
            prominence_frac=SPIKE_PROMINENCE_FRAC,
            min_distance_frac=SPIKE_MIN_DISTANCE_FRAC,
            width_rel_height=SPIKE_WIDTH_REL_HEIGHT,
        )

        spike_count_per_shot.append(spike["n_spikes"])

        if len(spike["widths_eV"]) > 0:
            all_spike_widths.append(spike["widths_eV"])

        if len(spike["spacings_eV"]) > 0:
            all_spike_spacings.append(spike["spacings_eV"])

    if all_spike_widths:
        all_spike_widths = np.concatenate(all_spike_widths)
        spike_width_mean = np.mean(all_spike_widths)
        spike_width_std = np.std(all_spike_widths)
    else:
        all_spike_widths = np.array([])
        spike_width_mean = np.nan
        spike_width_std = np.nan

    if all_spike_spacings:
        all_spike_spacings = np.concatenate(all_spike_spacings)
        spike_spacing_mean = np.mean(all_spike_spacings)
        spike_spacing_std = np.std(all_spike_spacings)
    else:
        all_spike_spacings = np.array([])
        spike_spacing_mean = np.nan
        spike_spacing_std = np.nan

    print("\n================ RESULT ================")
    print(f"Used shots                    : {used_shots}")
    print(f"Mean Gaussian center          : {x0_mean:.6f} eV ({x0_mean*1e-3:.9f} keV)")
    print(f"Mean Gaussian sigma           : {sigma_mean:.6f} eV")
    print(f"Mean Gaussian FWHM            : {fit_fwhm_eV:.6f} eV")
    print(f"Upper Gaussian center         : {x0_upper:.6f} eV ({x0_upper*1e-3:.9f} keV)")
    print(f"Upper Gaussian sigma          : {sigma_upper:.6f} eV")
    print(f"Mean fit peak amplitude       : {mean_peak_fit:.6f} uJ/eV")
    print(f"Fitted std peak amplitude     : {std_peak_fit:.6f} uJ/eV")
    print(f"1 - std/mean (peak-amplitude) : {stability_metric:.6f}")
    print(f"ROI center (auto)             : {x0_mean:.6f} eV ({x0_mean*1e-3:.9f} keV)")
    print(f"ROI width                     : {ROI_WIDTH_eV:.6f} eV")
    print(f"ROI left / right              : {roi_left_eV:.6f} / {roi_right_eV:.6f} eV")
    print(f"Delta W (mean spectrum ROI)   : {deltaW_uJ_mean_spec:.6f} uJ")
    print(f"Delta E (ROI)                 : {deltaE_eV:.6f} eV")
    print(f"Delta W / Delta E (mean spec) : {deltaW_over_deltaE_mean_spec:.6f} uJ/eV")
    print(f"Delta W (shots) mean ± std    : {deltaW_shot_mean:.6f} ± {deltaW_shot_std:.6f} uJ")
    print(f"Delta W / Delta E (shots)     : {deltaW_over_deltaE_shot_mean:.6f} ± {deltaW_over_deltaE_shot_std:.6f} uJ/eV")
    print(f"Delta W / Delta E std/mean    : {deltaW_over_deltaE_shot_rel_std:.6f}")
    print(f"Detected spikes (total)       : {len(all_spike_widths)}")
    print(f"Spike count / shot            : {spike_count_per_shot}")
    print(f"Spike width mean ± std        : {spike_width_mean:.6f} ± {spike_width_std:.6f} eV")
    print(f"Spike spacing mean ± std      : {spike_spacing_mean:.6f} ± {spike_spacing_std:.6f} eV")
    print("========================================\n")

    # --------------------------------------------------------
    # Plot
    # --------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.5, 6.0))

    # Individual shots
    for spec in spec_stack:
        ax.plot(freq_ref * 1e-3, spec, lw=0.8, alpha=0.10, color="0.35", zorder=1)

    # Std band
    ax.fill_between(
        freq_ref * 1e-3,
        lower,
        upper,
        facecolor="orange",
        edgecolor="orange",
        linewidth=1.0,
        alpha=0.32,
        label="Shot-to-shot std",
        zorder=3,
    )
    ax.plot(freq_ref * 1e-3, lower, lw=1.0, alpha=0.70, color="tab:orange", zorder=4)
    ax.plot(freq_ref * 1e-3, upper, lw=1.0, alpha=0.70, color="tab:orange", zorder=4)

    # Mean spectrum
    ax.plot(freq_ref * 1e-3, mean_spec, lw=2.8, color="tab:blue", label="Mean spectrum", zorder=5)

    # Gaussian fits
    ax.plot(
        fit_x_mean * 1e-3,
        fit_y_mean,
        lw=2.0,
        color="navy",
        ls="--",
        label="Gaussian fit (mean)",
        zorder=6,
    )

    ax.plot(
        fit_x_upper * 1e-3,
        fit_y_upper,
        lw=2.0,
        color="red",
        ls="--",
        label="Gaussian fit (upper)",
        zorder=6,
    )

    # ROI shaded band
    ax.axvspan(
        roi_left_eV * 1e-3,
        roi_right_eV * 1e-3,
        color="gray",
        alpha=0.15,
        label="ROI",
        zorder=2,
    )

    # ROI vertical dotted lines
    ax.axvline(roi_left_eV * 1e-3, color="black", lw=.5, ls=":", zorder=7)
    ax.axvline(roi_right_eV * 1e-3, color="black", lw=.5, ls=":", zorder=7)

    # Annotation text box
    textstr = (
        f"Shots used = {len(used_shots)}\n"
        f"Gaussian FWHM = {fit_fwhm_eV:.4f} eV\n"
        f"1 - std/mean = {stability_metric:.4f}\n"
        f"Spike width = {spike_width_mean:.4f} ± {spike_width_std:.4f} eV\n"
        f"Spike spacing = {spike_spacing_mean:.4f} ± {spike_spacing_std:.4f} eV\n"
        f"ROI width = {ROI_WIDTH_eV:.4f} eV\n"
        f"ΔW/ΔE (mean spec) = {deltaW_over_deltaE_mean_spec:.4f} μJ/eV\n"
        f"ΔW/ΔE (shots) = {deltaW_over_deltaE_shot_mean:.4f} ± {deltaW_over_deltaE_shot_std:.4f} μJ/eV\n"
        f"ΔW/ΔE std/mean = {deltaW_over_deltaE_shot_rel_std:.4f}\n"
    )
    ax.text(
        0.98, 0.95,
        textstr,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="black", alpha=0.92)
    )

    ax.set_xlabel(r"$E_{ph}$ (keV)")
    ax.set_ylabel(r"$dW/dE_{ph}$ ($\mu$J/eV)")
    ax.set_title(f"Average spectrum over {len(used_shots)} GENESIS shots")

    if xlim_keV is not None:
        ax.set_xlim(xlim_keV)

    if ylim is not None:
        ax.set_ylim(ylim)

    ax.grid(True, alpha=0.3)

    # Deduplicated legend with ROI included
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(unique.values(), unique.keys(), loc="upper left", framealpha=0.95)

    plt.tight_layout()

    outpng = os.path.join(base_dir, save_name)
    plt.savefig(outpng, dpi=300)
    plt.close(fig)

    print(f"Saved figure: {outpng}")


if __name__ == "__main__":
    main()
