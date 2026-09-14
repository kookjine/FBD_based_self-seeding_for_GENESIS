import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks, peak_widths

# ============================================================
# User settings
# ============================================================
h5file = '../outputs/Ref_10.0keV.out.h5'

xlim_keV = (10.00, 10.05)
save_name = None   # e.g. "farfield_spectrum_with_spikes.png"
show_peak_markers = True
show_width_lines = False   # set True if you want to visualize FWHM lines

# Spike detection parameters
SPIKE_HEIGHT_FRAC = 0.1       # peak height threshold relative to max
SPIKE_PROMINENCE_FRAC = 0.01   # prominence threshold relative to max
SPIKE_MIN_DISTANCE_FRAC = 0.00001  # minimum peak separation in index fraction
SPIKE_WIDTH_REL_HEIGHT = 0.5   # 0.5 -> FWHM


# ============================================================
# Utilities
# ============================================================
def compute_spectrum_from_farfield(hid, Nz):
    """
    Build spectrum from far-field intensity and phase at a selected z index.

    Returns
    -------
    freq : ndarray
        Photon energy axis [eV]
    spec : ndarray
        Spectrum [uJ/eV]
    """
    freq = hid['Global']['frequency'][()].astype(float)   # [eV]

    sig = hid['Field']['intensity-farfield'][()][Nz, :].astype(float)
    phi = hid['Field']['phase-farfield'][()][Nz, :].astype(float)
    energy_uJ = hid['Field']['Global']['energy'][()][Nz].astype(float) * 1e6  # [uJ]

    signal = np.sqrt(np.maximum(sig, 0.0)) * np.exp(1j * phi)
    spec = np.abs(np.fft.fftshift(np.fft.fft(signal)))**2

    df = freq[1] - freq[0]
    spec_sum = np.sum(spec)
    if spec_sum <= 0:
        raise ValueError("Spectrum sum is non-positive.")

    norm = energy_uJ / spec_sum / df
    spec = norm * spec   # [uJ/eV]

    return freq, spec


def analyze_spikes(x, y,
                   height_frac=0.10,
                   prominence_frac=0.05,
                   min_distance_frac=0.004,
                   width_rel_height=0.5):
    """
    Detect spikes and compute FWHM widths.

    Parameters
    ----------
    x : ndarray
        x-axis [eV]
    y : ndarray
        spectrum [uJ/eV]

    Returns
    -------
    result : dict
        {
            "peaks": peak indices,
            "peak_x": peak positions [eV],
            "peak_y": peak heights,
            "n_spikes": number of peaks,
            "widths_idx": widths in index units,
            "widths_eV": widths in eV,
            "width_mean": mean width in eV,
            "width_std": std width in eV,
            "spacings_eV": spacing between adjacent spikes [eV],
            "spacing_mean": mean spacing in eV,
            "spacing_std": std spacing in eV,
            "left_ips": left intersection positions in index units,
            "right_ips": right intersection positions in index units,
            "width_heights": y level used for width measurement
        }
    """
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
            "spacings_eV": np.array([]),
            "spacing_mean": np.nan,
            "spacing_std": np.nan,
            "left_ips": np.array([]),
            "right_ips": np.array([]),
            "width_heights": np.array([]),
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
            "spacings_eV": np.array([]),
            "spacing_mean": np.nan,
            "spacing_std": np.nan,
            "left_ips": np.array([]),
            "right_ips": np.array([]),
            "width_heights": np.array([]),
        }

    widths_idx, width_heights, left_ips, right_ips = peak_widths(
        y, peaks, rel_height=width_rel_height
    )

    dx = np.mean(np.diff(x))
    widths_eV = widths_idx * dx

    peak_x = x[peaks]
    spacings_eV = np.diff(peak_x)

    return {
        "peaks": peaks,
        "peak_x": peak_x,
        "peak_y": y[peaks],
        "n_spikes": len(peaks),
        "widths_idx": widths_idx,
        "widths_eV": widths_eV,
        "width_mean": np.mean(widths_eV) if len(widths_eV) > 0 else np.nan,
        "width_std": np.std(widths_eV) if len(widths_eV) > 0 else np.nan,
        "spacings_eV": spacings_eV,
        "spacing_mean": np.mean(spacings_eV) if len(spacings_eV) > 0 else np.nan,
        "spacing_std": np.std(spacings_eV) if len(spacings_eV) > 0 else np.nan,
        "left_ips": left_ips,
        "right_ips": right_ips,
        "width_heights": width_heights,
    }


def interp_index_to_x(x, idx_float):
    """
    Convert floating index positions from peak_widths into x-axis positions.
    """
    i0 = np.floor(idx_float).astype(int)
    i1 = np.clip(i0 + 1, 0, len(x) - 1)
    i0 = np.clip(i0, 0, len(x) - 1)
    frac = idx_float - i0
    return x[i0] + frac * (x[i1] - x[i0])


# ============================================================
# Main
# ============================================================
with h5py.File(h5file, 'r') as hid:
    s = hid['Global']['s'][()] / 3e8 * 1e15
    energy_all = hid['Field']['Global']['energy'][()] * 1e6  # [uJ]
    Nz = len(energy_all) - 1

    power = hid['Field']['power'][()][Nz, :] * 1e-9  # [MW]
    farfield = hid['Field']['intensity-farfield'][()][Nz, :] * 1e-24  # [GW/umrad^2]

    freq, spec = compute_spectrum_from_farfield(hid, Nz)

# Spike analysis
spike = analyze_spikes(
    freq,
    spec,
    height_frac=SPIKE_HEIGHT_FRAC,
    prominence_frac=SPIKE_PROMINENCE_FRAC,
    min_distance_frac=SPIKE_MIN_DISTANCE_FRAC,
    width_rel_height=SPIKE_WIDTH_REL_HEIGHT,
)

print("\n================ SPIKE ANALYSIS ================")
print(f"Nz index                 : {Nz}")
print(f"Detected spikes          : {spike['n_spikes']}")
print(f"Spike width mean         : {spike['width_mean']:.6f} eV")
print(f"Spike width std          : {spike['width_std']:.6f} eV")
print(f"Peak positions [eV]      : {spike['peak_x']}")
print(f"Spike spacings [eV]      : {spike['spacings_eV']}")
print(f"Spike spacing mean       : {spike['spacing_mean']:.6f} eV")
print(f"Spike spacing std        : {spike['spacing_std']:.6f} eV")
print("================================================\n")

# ============================================================
# Plot
# ============================================================
fig, ax1 = plt.subplots(figsize=(8, 6))

ax1.plot(freq * 1e-3, spec, lw=1.5, label='Spectrum')

# Peak markers
if show_peak_markers and spike['n_spikes'] > 0:
    ax1.plot(
        spike['peak_x'] * 1e-3,
        spike['peak_y'],
        'ro',
        ms=4,
        label='Detected spikes'
    )

# Optional FWHM width lines
if show_width_lines and spike['n_spikes'] > 0:
    left_x = interp_index_to_x(freq, spike['left_ips'])
    right_x = interp_index_to_x(freq, spike['right_ips'])

    for xl, xr, yh in zip(left_x, right_x, spike['width_heights']):
        ax1.hlines(
            yh,
            xl * 1e-3,
            xr * 1e-3,
            colors='green',
            linestyles='--',
            linewidth=1.0,
            alpha=0.8
        )

# Letter box
textstr = (
    f"# spikes = {spike['n_spikes']}\n"
    f"width = {spike['width_mean']:.4f} ± {spike['width_std']:.4f} eV\n"
    f"spacing = {spike['spacing_mean']:.4f} ± {spike['spacing_std']:.4f} eV"
)

ax1.text(
    0.98, 0.95,
    textstr,
    transform=ax1.transAxes,
    ha='right',
    va='top',
    fontsize=10,
    bbox=dict(boxstyle='round', facecolor='white', edgecolor='black', alpha=0.92)
)

ax1.set_xlim(xlim_keV)
ax1.set_xlabel(r'$E_{ph}$ (keV)')
ax1.set_ylabel(r'$P(E_{ph})$ ($\mu$J/eV)')
ax1.grid(True, alpha=0.3)
ax1.legend(loc='upper left')

plt.tight_layout()

if save_name is None:
    save_name = f"farfield_spectrum_{Nz}_spike_analysis.png"

plt.savefig(save_name, dpi=300)
plt.show()
