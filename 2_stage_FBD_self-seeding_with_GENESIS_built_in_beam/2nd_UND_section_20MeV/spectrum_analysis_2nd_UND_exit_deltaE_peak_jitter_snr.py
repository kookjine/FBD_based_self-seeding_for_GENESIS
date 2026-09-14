import os
import glob
import h5py
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline

# ============================================================
# User settings
# ============================================================
base_dir = "/home4/pal/kmoon/GENESIS/built_in_tests/SS_10keV_36fs/without_chirp/2nd_UND_section_20MeV"
shots = range(1, 101)
rootname = "built_in_10keV.out.h5"

# 0: entrance of saved z-grid, -1: exit of saved z-grid
Nz_index = -1

# Absolute-energy window used only for the spline fit.
FIT_XLIM_KEV = (9.985, 10.015)

# Horizontal-axis range relative to the mean-spectrum peak center.
DELTA_E_XLIM_EV = (-40.0, 40.0)

# Window for finding each shot's peak spectral intensity.
# The limits are relative to the mean-spectrum peak center.
# Set to None to search the full calculated spectrum.
PEAK_JITTER_DELTA_E_RANGE_EV = (-1.0, 1.0)
PEAK_JITTER_DDOF = 0

# Spectral signal-to-noise ratio options.
# The signal energy is integrated in a window centered at the
# mean-spectrum peak. The total signal-window width is
# SNR_SIGNAL_BANDWIDTH_FACTOR times the reference FWHM.
# Set SNR_REFERENCE_FWHM_EV to None to use the fitted mean-spectrum FWHM.
# Enter the known seed FWHM here to reproduce a seed-bandwidth definition.
SNR_REFERENCE_FWHM_EV = None
SNR_SIGNAL_BANDWIDTH_FACTOR = 2.0

# Total spectral range used for signal + noise energy.
# None uses the full calculated spectrum. A tuple uses a delta-E range
# relative to the mean-spectrum peak, for example (-20.0, 20.0).
SNR_TOTAL_DELTA_E_RANGE_EV = None

# "ratio_of_means": mean signal energy divided by mean noise energy.
# "mean_of_ratios": arithmetic mean of shot-by-shot SNR values.
SNR_AVERAGING_MODE = "ratio_of_means"

# Vertical-axis scale: "linear" or "log"
Y_AXIS_SCALE = "log"

# Y-axis ranges for each scale. Set either one to None for automatic limits.
Y_LIM_LINEAR = (0.0, 10000.0)
Y_LIM_LOG = (1.0, 1.0e5)
Y_LOG_BASE = 10.0

save_name = "average_spectrum_spline_2nd_UND_exit_deltaE.png"

# Zero padding makes the plotted FFT energy grid denser.
USE_ZERO_PADDING = True
ZERO_PAD_FACTOR = 8
ZERO_PAD_ENERGY_SIGN = +1  # Change to -1 if the padded spectrum is mirrored.

# Spline fit and bandwidth options
FIT_USE_XLIM = True
SPLINE_DENSE_FACTOR = 8
SPLINE_DEGREE = 3
SPLINE_SMOOTHING_FACTOR = None  # Use None for automatic smoothing.
SPLINE_SMOOTHING_SCALE = 20.0   # Increase for a smoother envelope.
WIDTH_FRACTION = 0.5            # 0.5 gives outer FWHM of the spline curve.

# Plot style
PLOT_INDIVIDUAL_SHOTS = True
INDIVIDUAL_SHOT_ALPHA = 0.08
INDIVIDUAL_SHOT_LW = 0.8
STD_ALPHA = 0.32
PEAK_JITTER_LEGEND_DECIMALS = 1
SNR_LEGEND_DECIMALS = 2


def find_shot_file(base, shot, rootname):
    patterns = [
        f"{base}/shot_{shot}/latter/outputs/{rootname}",
        f"{base}/shot_{shot}/latter/{rootname}",
        f"{base}/shot_{shot}/outputs/{rootname}",
        f"{base}/shot_{shot}/{rootname}",
    ]
    files = []
    for pattern in patterns:
        files.extend(glob.glob(pattern, recursive=True))
    if not files:
        return None
    return sorted(files, key=os.path.getmtime, reverse=True)[0]


def get_dataset(h5, candidates):
    for path in candidates:
        if path in h5:
            return h5[path][()]
    raise KeyError(f"Dataset not found. Candidates: {candidates}")


def normalize_spectrum(spec_raw, energy_uJ, freq_eV):
    dE = float(np.mean(np.diff(freq_eV)))
    if dE <= 0:
        raise ValueError("Frequency axis must be increasing")
    area = np.sum(spec_raw) * dE
    if area <= 0:
        raise ValueError("Raw spectrum area is non-positive")
    return spec_raw * (energy_uJ / area)


def compute_spectrum_from_file(h5file, nz_index):
    with h5py.File(h5file, "r") as h5:
        freq = np.asarray(get_dataset(h5, ["Global/frequency", "/Global/frequency"]), dtype=float).ravel()
        s_m = np.asarray(get_dataset(h5, ["Global/s", "/Global/s"]), dtype=float).ravel()
        intensity = np.asarray(get_dataset(h5, ["Field/intensity-farfield", "/Field/intensity-farfield"]), dtype=float)
        phase = np.asarray(get_dataset(h5, ["Field/phase-farfield", "/Field/phase-farfield"]), dtype=float)
        energy = np.asarray(get_dataset(h5, ["Field/Global/energy", "/Field/Global/energy"]), dtype=float).ravel()

    if intensity.ndim != 2 or phase.ndim != 2:
        raise ValueError(f"Unexpected field dimensions: intensity={intensity.shape}, phase={phase.shape}")

    nz = intensity.shape[0]
    idx = nz_index if nz_index >= 0 else nz + nz_index
    if idx < 0 or idx >= nz:
        raise IndexError(f"Nz_index={nz_index} is out of range for nz={nz}")

    sig = intensity[idx, :]
    phi = phase[idx, :]
    energy_uJ = energy[idx] * 1.0e6
    field_t = np.sqrt(np.maximum(sig, 0.0)) * np.exp(1j * phi)

    if USE_ZERO_PADDING:
        if len(s_m) != len(field_t):
            raise ValueError(f"Global/s length {len(s_m)} does not match field length {len(field_t)}")
        c_m_per_s = 299792458.0
        h_eVs = 4.135667696e-15
        dt_s = float(np.mean(np.diff(s_m)) / c_m_per_s)
        nfft = int(max(1, ZERO_PAD_FACTOR) * len(field_t))
        spec_raw = np.abs(np.fft.fftshift(np.fft.fft(field_t, n=nfft))) ** 2
        df_Hz = np.fft.fftshift(np.fft.fftfreq(nfft, d=dt_s))
        E0_eV = float(freq[len(freq) // 2])
        freq_eV = E0_eV + float(ZERO_PAD_ENERGY_SIGN) * h_eVs * df_Hz
        order = np.argsort(freq_eV)
        freq_eV = freq_eV[order]
        spec_raw = spec_raw[order]
    else:
        freq_eV = freq.copy()
        spec_raw = np.abs(np.fft.fftshift(np.fft.fft(field_t))) ** 2

    return freq_eV, normalize_spectrum(spec_raw, energy_uJ, freq_eV)


def estimate_smoothing(y, scale):
    y = np.asarray(y, dtype=float)
    if len(y) < 5:
        return 0.0
    d2 = np.diff(y, n=2)
    med = np.nanmedian(d2)
    mad = np.nanmedian(np.abs(d2 - med))
    sigma = mad / (0.6745 * np.sqrt(6.0)) if mad > 0 else 0.0
    if not np.isfinite(sigma) or sigma <= 0:
        positive = y[np.isfinite(y) & (y > 0)]
        sigma = 0.02 * np.nanmax(positive) if len(positive) else 0.0
    return float(scale) * len(y) * sigma ** 2


def fit_spline_curve(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if FIT_USE_XLIM and FIT_XLIM_KEV is not None:
        mask &= (x >= FIT_XLIM_KEV[0] * 1.0e3) & (x <= FIT_XLIM_KEV[1] * 1.0e3)

    x_fit = x[mask]
    y_fit = y[mask]
    if len(x_fit) < max(5, SPLINE_DEGREE + 2):
        raise ValueError("Not enough points for spline fitting")

    order = np.argsort(x_fit)
    x_fit = x_fit[order]
    y_fit = y_fit[order]
    x_fit, unique_idx = np.unique(x_fit, return_index=True)
    y_fit = y_fit[unique_idx]

    xmin, xmax = float(x_fit[0]), float(x_fit[-1])
    span = max(xmax - xmin, 1.0e-12)
    xn = (x_fit - xmin) / span
    s = estimate_smoothing(y_fit, SPLINE_SMOOTHING_SCALE) if SPLINE_SMOOTHING_FACTOR is None else float(SPLINE_SMOOTHING_FACTOR)
    spline = UnivariateSpline(xn, y_fit, k=int(SPLINE_DEGREE), s=s)

    n_dense = max(len(x_fit) * int(SPLINE_DENSE_FACTOR), 200)
    x_dense = np.linspace(xmin, xmax, n_dense)
    y_dense = spline((x_dense - xmin) / span)
    return x_dense, np.clip(y_dense, 0.0, None), s


def find_peak_center(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if not np.any(mask):
        raise ValueError("No finite points are available for peak-center search")
    return float(x[mask][np.argmax(y[mask])])


def calculate_peak_intensity_jitter(freq_eV, spec_stack, peak_center_eV):
    freq_eV = np.asarray(freq_eV, dtype=float).ravel()
    spec_stack = np.asarray(spec_stack, dtype=float)
    if spec_stack.ndim != 2 or spec_stack.shape[1] != freq_eV.size:
        raise ValueError("Spectrum stack and frequency grid are not aligned")

    mask = np.isfinite(freq_eV)
    if PEAK_JITTER_DELTA_E_RANGE_EV is not None:
        left, right = map(float, PEAK_JITTER_DELTA_E_RANGE_EV)
        if right <= left:
            raise ValueError("Invalid PEAK_JITTER_DELTA_E_RANGE_EV")
        delta_eV = freq_eV - float(peak_center_eV)
        mask &= (delta_eV >= left) & (delta_eV <= right)
    if not np.any(mask):
        raise ValueError("No frequency point is available in the peak-jitter window")

    peak_values = []
    for spec in spec_stack:
        valid = mask & np.isfinite(spec)
        peak_values.append(np.nanmax(spec[valid]) if np.any(valid) else np.nan)
    peak_values = np.asarray(peak_values, dtype=float)
    peak_values = peak_values[np.isfinite(peak_values)]

    ddof = int(PEAK_JITTER_DDOF)
    if ddof < 0 or peak_values.size <= ddof:
        raise ValueError("PEAK_JITTER_DDOF is incompatible with the shot count")
    mean_peak = float(np.mean(peak_values))
    std_peak = float(np.std(peak_values, ddof=ddof))
    jitter_percent = 100.0 * std_peak / mean_peak if mean_peak > 0.0 else np.nan
    return peak_values, mean_peak, std_peak, jitter_percent


def integrate_spectral_density(freq_eV, spectrum, mask):
    freq_eV = np.asarray(freq_eV, dtype=float).ravel()
    spectrum = np.asarray(spectrum, dtype=float).ravel()
    mask = np.asarray(mask, dtype=bool).ravel()

    if freq_eV.size != spectrum.size or mask.size != freq_eV.size:
        raise ValueError("Frequency, spectrum, and mask arrays are not aligned")

    valid = mask & np.isfinite(freq_eV) & np.isfinite(spectrum)
    x = freq_eV[valid]
    y = spectrum[valid]
    if x.size < 2:
        return np.nan

    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def calculate_signal_to_noise_ratio(
    freq_eV, spec_stack, peak_center_eV, fitted_width_eV,
):
    freq_eV = np.asarray(freq_eV, dtype=float).ravel()
    spec_stack = np.asarray(spec_stack, dtype=float)
    if spec_stack.ndim != 2 or spec_stack.shape[1] != freq_eV.size:
        raise ValueError("Spectrum stack and frequency grid are not aligned")

    if SNR_REFERENCE_FWHM_EV is None:
        reference_fwhm_eV = float(fitted_width_eV)
        reference_source = "fitted mean-spectrum FWHM"
    else:
        reference_fwhm_eV = float(SNR_REFERENCE_FWHM_EV)
        reference_source = "user-specified reference FWHM"

    if not np.isfinite(reference_fwhm_eV) or reference_fwhm_eV <= 0.0:
        raise ValueError("The SNR reference FWHM must be finite and positive")

    bandwidth_factor = float(SNR_SIGNAL_BANDWIDTH_FACTOR)
    if not np.isfinite(bandwidth_factor) or bandwidth_factor <= 0.0:
        raise ValueError("SNR_SIGNAL_BANDWIDTH_FACTOR must be positive")

    signal_bandwidth_eV = bandwidth_factor * reference_fwhm_eV
    signal_half_width_eV = 0.5 * signal_bandwidth_eV
    delta_eV = freq_eV - float(peak_center_eV)

    signal_mask = (
        np.isfinite(freq_eV)
        & (delta_eV >= -signal_half_width_eV)
        & (delta_eV <= signal_half_width_eV)
    )
    if np.count_nonzero(signal_mask) < 2:
        raise ValueError("The SNR signal window contains fewer than two points")

    total_mask = np.isfinite(freq_eV)
    if SNR_TOTAL_DELTA_E_RANGE_EV is None:
        total_window = None
    else:
        left, right = map(float, SNR_TOTAL_DELTA_E_RANGE_EV)
        if not np.isfinite(left) or not np.isfinite(right) or right <= left:
            raise ValueError("Invalid SNR_TOTAL_DELTA_E_RANGE_EV")
        if left > -signal_half_width_eV or right < signal_half_width_eV:
            raise ValueError("The SNR total range must contain the full signal window")
        total_mask &= (delta_eV >= left) & (delta_eV <= right)
        total_window = (left, right)

    if np.count_nonzero(total_mask) < 2:
        raise ValueError("The SNR total window contains fewer than two points")

    signal_energies = []
    noise_energies = []
    snr_values = []
    for spectrum in spec_stack:
        total_energy = integrate_spectral_density(freq_eV, spectrum, total_mask)
        signal_energy = integrate_spectral_density(freq_eV, spectrum, signal_mask)
        noise_energy = total_energy - signal_energy

        valid = (
            np.isfinite(total_energy)
            and np.isfinite(signal_energy)
            and np.isfinite(noise_energy)
            and signal_energy >= 0.0
            and noise_energy > 0.0
        )
        if valid:
            signal_energies.append(signal_energy)
            noise_energies.append(noise_energy)
            snr_values.append(signal_energy / noise_energy)

    signal_energies = np.asarray(signal_energies, dtype=float)
    noise_energies = np.asarray(noise_energies, dtype=float)
    snr_values = np.asarray(snr_values, dtype=float)
    if snr_values.size == 0:
        raise ValueError("No valid shot is available for the SNR calculation")

    averaging_mode = str(SNR_AVERAGING_MODE).strip().lower()
    if averaging_mode == "ratio_of_means":
        snr = float(np.mean(signal_energies) / np.mean(noise_energies))
    elif averaging_mode == "mean_of_ratios":
        snr = float(np.mean(snr_values))
    else:
        raise ValueError(
            f"Invalid SNR_AVERAGING_MODE '{SNR_AVERAGING_MODE}'. "
            "Use 'ratio_of_means' or 'mean_of_ratios'."
        )

    return {
        "snr": snr,
        "shot_snr_values": snr_values,
        "signal_energies_uJ": signal_energies,
        "noise_energies_uJ": noise_energies,
        "mean_signal_energy_uJ": float(np.mean(signal_energies)),
        "mean_noise_energy_uJ": float(np.mean(noise_energies)),
        "reference_fwhm_eV": reference_fwhm_eV,
        "reference_source": reference_source,
        "signal_bandwidth_eV": signal_bandwidth_eV,
        "signal_delta_e_range_eV": (-signal_half_width_eV, signal_half_width_eV),
        "total_delta_e_range_eV": total_window,
        "averaging_mode": averaging_mode,
    }


def width_at_fraction_outer(x, y, fraction):
    if len(x) < 5 or np.nanmax(y) <= 0:
        return np.nan, np.nan, np.nan, np.nan
    level = float(fraction) * float(np.nanmax(y))
    idx = np.where(y >= level)[0]
    if len(idx) == 0:
        return np.nan, np.nan, np.nan, level

    left_i, right_i = int(idx[0]), int(idx[-1])
    x_left = float(x[left_i])
    x_right = float(x[right_i])

    if left_i > 0 and y[left_i] != y[left_i - 1]:
        x1, y1 = x[left_i - 1], y[left_i - 1]
        x2, y2 = x[left_i], y[left_i]
        x_left = float(x1 + (level - y1) * (x2 - x1) / (y2 - y1))

    if right_i < len(x) - 1 and y[right_i + 1] != y[right_i]:
        x1, y1 = x[right_i], y[right_i]
        x2, y2 = x[right_i + 1], y[right_i + 1]
        x_right = float(x1 + (level - y1) * (x2 - x1) / (y2 - y1))

    return x_left, x_right, x_right - x_left, level


def load_all_spectra():
    freq_all, spec_all, used_shots = [], [], []
    for shot in shots:
        h5file = find_shot_file(base_dir, shot, rootname)
        if h5file is None:
            print(f"[WARN] shot_{shot}: file not found")
            continue
        try:
            freq_eV, spec = compute_spectrum_from_file(h5file, Nz_index)
            freq_all.append(freq_eV)
            spec_all.append(spec)
            used_shots.append(shot)
            print(f"[OK] shot_{shot} loaded: {h5file}")
        except Exception as exc:
            print(f"[WARN] shot_{shot}: failed to read spectrum -> {exc}")

    if not spec_all:
        raise RuntimeError("No valid shots were loaded")

    freq_ref = freq_all[0]
    for shot, freq_eV in zip(used_shots, freq_all):
        if len(freq_eV) != len(freq_ref) or not np.allclose(freq_eV, freq_ref):
            raise ValueError(f"Frequency grid mismatch found at shot_{shot}")

    return freq_ref, np.vstack(spec_all), used_shots


def get_y_axis_configuration():
    yscale = str(Y_AXIS_SCALE).strip().lower()
    if yscale not in {"linear", "log"}:
        raise ValueError(
            f"Invalid Y_AXIS_SCALE '{Y_AXIS_SCALE}'. "
            "Use 'linear' or 'log'."
        )

    plot_ylim = Y_LIM_LINEAR if yscale == "linear" else Y_LIM_LOG
    if plot_ylim is not None:
        if len(plot_ylim) != 2:
            raise ValueError("Y-axis limits must contain exactly two values")
        lower, upper = map(float, plot_ylim)
        if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
            raise ValueError(f"Invalid Y-axis limits: {plot_ylim}")
        if yscale == "log" and lower <= 0.0:
            raise ValueError("The lower Y-axis limit must be positive for log scale")
        plot_ylim = (lower, upper)

    if yscale == "log" and float(Y_LOG_BASE) <= 1.0:
        raise ValueError("Y_LOG_BASE must be greater than 1")

    return yscale, plot_ylim


def make_plot(
    freq_ref, spec_stack, used_shots, fit_x, fit_y, width_eV,
    peak_center_eV, peak_jitter_percent, spectral_snr,
):
    yscale, plot_ylim = get_y_axis_configuration()

    mean_spec = np.nanmean(spec_stack, axis=0)
    std_spec = np.nanstd(spec_stack, axis=0)
    lower = np.maximum(mean_spec - std_spec, 0.0)
    upper = mean_spec + std_spec
    delta_freq_eV = freq_ref - peak_center_eV
    delta_fit_eV = fit_x - peak_center_eV

    fig, ax = plt.subplots(figsize=(6.5, 6.0))
    if PLOT_INDIVIDUAL_SHOTS:
        for spec in spec_stack:
            ax.plot(delta_freq_eV, spec, lw=INDIVIDUAL_SHOT_LW, alpha=INDIVIDUAL_SHOT_ALPHA, color="0.35", zorder=1)

    ax.fill_between(
        delta_freq_eV, lower, upper,
        facecolor="orange", edgecolor="orange", linewidth=1.0,
        alpha=STD_ALPHA, label="Shot-to-shot std", zorder=3,
    )
    ax.plot(delta_freq_eV, lower, lw=0.5, alpha=0.70, color="tab:orange", zorder=4)
    ax.plot(delta_freq_eV, upper, lw=0.5, alpha=0.70, color="tab:orange", zorder=4)
    ax.plot(delta_freq_eV, mean_spec, lw=1.5, color="tab:blue", label="Mean spectrum", zorder=5)
    ax.plot(delta_fit_eV, fit_y, lw=1.0, color="navy", ls="--",
            label=f"Spline fit (mean) FWHM: {width_eV:.4f} eV", zorder=6)
    ax.plot(
        [], [], linestyle="none", marker="", alpha=0.0,
        label=(
            "Peak spectral intensity jitter: "
            f"{peak_jitter_percent:.{PEAK_JITTER_LEGEND_DECIMALS}f}% (RMS)"
        ),
    )
    ax.plot(
        [], [], linestyle="none", marker="", alpha=0.0,
        label=f"Signal-to-noise ratio: {spectral_snr:.{SNR_LEGEND_DECIMALS}f}",
    )

    if yscale == "log":
        ax.set_yscale("log", base=Y_LOG_BASE, nonpositive="clip")
    else:
        ax.set_yscale("linear")

    ax.set_xlabel(r"$\Delta E_{ph}=E_{ph}-E_{ph,\mathrm{peak}}$ (eV)")
    ax.set_ylabel(r"$dW/dE_{ph}$ ($\mu$J/eV)")
    ax.set_title(f"Average spectrum over {len(used_shots)} GENESIS shots")
    ax.set_xlim(DELTA_E_XLIM_EV)
    if plot_ylim is not None:
        ax.set_ylim(plot_ylim)
    grid_which = "both" if yscale == "log" else "major"
    ax.grid(True, which=grid_which, alpha=0.3)
    ax.legend(loc="upper left", framealpha=0.95)
    plt.tight_layout()

    outpng = os.path.join(base_dir, save_name)
    plt.savefig(outpng, dpi=300)
    plt.close(fig)
    print(f"Saved figure: {outpng}")


def main():
    freq_ref, spec_stack, used_shots = load_all_spectra()
    mean_spec = np.nanmean(spec_stack, axis=0)
    fit_x, fit_y, smoothing = fit_spline_curve(freq_ref, mean_spec)
    peak_center_eV = find_peak_center(fit_x, fit_y)
    left_eV, right_eV, width_eV, _ = width_at_fraction_outer(fit_x, fit_y, WIDTH_FRACTION)
    peak_values, mean_peak, std_peak, peak_jitter = calculate_peak_intensity_jitter(
        freq_ref, spec_stack, peak_center_eV
    )
    snr_result = calculate_signal_to_noise_ratio(
        freq_ref, spec_stack, peak_center_eV, width_eV
    )
    yscale, plot_ylim = get_y_axis_configuration()

    if PEAK_JITTER_DELTA_E_RANGE_EV is None:
        peak_window_text = "full calculated spectrum"
    else:
        peak_window_text = (
            f"{PEAK_JITTER_DELTA_E_RANGE_EV[0]:.3f} to "
            f"{PEAK_JITTER_DELTA_E_RANGE_EV[1]:.3f} eV relative to mean peak"
        )

    print("\n================ RESULT ================")
    print(f"Used shots              : {used_shots}")
    print(f"Nz index                : {Nz_index}")
    print(f"Zero padding            : {USE_ZERO_PADDING}")
    print(f"Zero pad factor         : {ZERO_PAD_FACTOR if USE_ZERO_PADDING else 1}")
    print(f"Spline smoothing factor : {smoothing:.6e}")
    print(f"Mean peak center        : {peak_center_eV:.6f} eV ({peak_center_eV * 1e-3:.9f} keV)")
    print(f"Delta-E plot range      : {DELTA_E_XLIM_EV[0]:.3f} to {DELTA_E_XLIM_EV[1]:.3f} eV")
    print(f"Y-axis scale            : {yscale}")
    print(f"Y-axis limits           : {plot_ylim}")
    print(f"Width fraction          : {WIDTH_FRACTION:.3f}")
    print(f"Spline width            : {width_eV:.6f} eV")
    print(f"Width left / right abs. : {left_eV:.6f} / {right_eV:.6f} eV")
    print(f"Width left / right dE   : {left_eV - peak_center_eV:.6f} / {right_eV - peak_center_eV:.6f} eV")
    print(f"Peak jitter window      : {peak_window_text}")
    print(f"Peak values used        : {len(peak_values)}")
    print(f"Mean peak spec. int.    : {mean_peak:.6g} uJ/eV")
    print(f"Peak spec. int. std     : {std_peak:.6g} uJ/eV")
    print(f"Peak spec. int. jitter  : {peak_jitter:.6g} % (RMS)")
    print(f"SNR reference source    : {snr_result['reference_source']}")
    print(f"SNR reference FWHM      : {snr_result['reference_fwhm_eV']:.6f} eV")
    print(f"SNR signal bandwidth    : {snr_result['signal_bandwidth_eV']:.6f} eV")
    print(
        "SNR signal dE range    : "
        f"{snr_result['signal_delta_e_range_eV'][0]:.6f} to "
        f"{snr_result['signal_delta_e_range_eV'][1]:.6f} eV"
    )
    if snr_result["total_delta_e_range_eV"] is None:
        print("SNR total dE range     : full calculated spectrum")
    else:
        print(
            "SNR total dE range     : "
            f"{snr_result['total_delta_e_range_eV'][0]:.6f} to "
            f"{snr_result['total_delta_e_range_eV'][1]:.6f} eV"
        )
    print(f"SNR averaging mode      : {snr_result['averaging_mode']}")
    print(f"Mean signal energy      : {snr_result['mean_signal_energy_uJ']:.6g} uJ")
    print(f"Mean noise energy       : {snr_result['mean_noise_energy_uJ']:.6g} uJ")
    print(f"Signal-to-noise ratio   : {snr_result['snr']:.6g}")
    print("========================================\n")

    make_plot(
        freq_ref, spec_stack, used_shots, fit_x, fit_y, width_eV,
        peak_center_eV, peak_jitter, snr_result["snr"],
    )


if __name__ == "__main__":
    main()
