import os
import glob
import h5py
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


# ============================================================
# User settings
# ============================================================
base_dir = "/home4/pal/kmoon/GENESIS/built_in_tests/scanning_duration/0.1um"
shots = range(1, 61)
rootname = "built_in_5keV.out.h5"
Nz_index = -1

# ----------- filtering width scan range (🔥 핵심) -----------
WIDTH_MIN_eV = 0.01
WIDTH_MAX_eV = 20.0
N_WIDTH = 1000   # resolution
# ------------------------------------------------------------
# Plot axis range
XLIM = (0.0, WIDTH_MAX_eV)     # eV (None이면 자동)
YLIM = (0.0, 1.0)     # None이면 자동

# ============================================================
# Utilities (필수 최소만 유지)
# ============================================================
def find_shot_file(base, i, rootname):
    patterns = [
        f"{base}/shot_{i}/latter/outputs/{rootname}",
        f"{base}/shot_{i}/latter/{rootname}",
        f"{base}/shot_{i}/outputs/{rootname}",
        f"{base}/shot_{i}/{rootname}",
    ]
    files = []
    for p in patterns:
        files += glob.glob(p)
    if not files:
        return None
    return sorted(files)[-1]


def get_dataset(h5, paths):
    for p in paths:
        if p in h5:
            return h5[p][()]
    raise KeyError


def compute_spectrum(h5file):
    with h5py.File(h5file, "r") as h5:
        freq = get_dataset(h5, ["Global/frequency"]).ravel()
        inten = get_dataset(h5, ["Field/intensity-farfield"])
        phase = get_dataset(h5, ["Field/phase-farfield"])
        energy = get_dataset(h5, ["Field/Global/energy"]).ravel()

    sig = inten[Nz_index]
    phi = phase[Nz_index]

    field = np.sqrt(sig) * np.exp(1j * phi)
    spec = np.abs(np.fft.fftshift(np.fft.fft(field)))**2

    df = freq[1] - freq[0]
    spec *= (energy[Nz_index]*1e6)/(np.sum(spec)*df)

    return freq, spec


def gaussian(x, A, x0, sigma, offset):
    return A*np.exp(-0.5*((x-x0)/sigma)**2) + offset


def fit_center(freq, spec):
    x0 = freq[np.argmax(spec)]
    A0 = np.max(spec)
    sigma0 = (freq[-1]-freq[0])/10

    popt, _ = curve_fit(gaussian, freq, spec, p0=[A0, x0, sigma0, 0])
    return popt[1]  # x0


def compute_deltaW_over_deltaE(freq, spec, center, width):
    half = width/2
    mask = (freq >= center-half) & (freq <= center+half)
    x = freq[mask]
    y = spec[mask]

    if len(x) < 2:
        return np.nan

    dW = np.trapz(y, x)
    return dW / width


# ============================================================
# Main
# ============================================================
def main():

    # ---------- load spectra ----------
    specs = []
    for i in shots:
        f = find_shot_file(base_dir, i, rootname)
        if f is None:
            continue
        freq, spec = compute_spectrum(f)
        specs.append(spec)

    specs = np.array(specs)
    mean_spec = np.mean(specs, axis=0)

    # ---------- center from Gaussian fit ----------
    x0_mean = fit_center(freq, mean_spec)

    print(f"Gaussian center = {x0_mean:.6f} eV")

    # ---------- width scan ----------
    widths = np.linspace(WIDTH_MIN_eV, WIDTH_MAX_eV, N_WIDTH)

    rel_fluct_list = []
    mean_list = []
    std_list = []

    for w in widths:
        values = []

        for spec in specs:
            val = compute_deltaW_over_deltaE(freq, spec, x0_mean, w)
            if np.isfinite(val):
                values.append(val)

        values = np.array(values)

        if len(values) < 2:
            rel_fluct_list.append(np.nan)
            mean_list.append(np.nan)
            std_list.append(np.nan)
            continue

        mean = np.mean(values)
        std = np.std(values)

        rel_fluct = std / mean if mean != 0 else np.nan

        rel_fluct_list.append(rel_fluct)
        mean_list.append(mean)
        std_list.append(std)

    rel_fluct_list = np.array(rel_fluct_list)

    # ---------- plot ----------
    plt.figure(figsize=(6,5))
    plt.plot(widths, rel_fluct_list, lw=2)

    if XLIM is not None:
        plt.xlim(XLIM)
    if YLIM is not None:
        plt.ylim(YLIM)

    plt.xlabel("Filtering width ΔE (eV)")
    plt.ylabel("ΔW/ΔE std / mean")
    plt.title("Fluctuation vs filtering width")

    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, "deltaW_over_deltaE_scan.png"), dpi=300)
    plt.close()

    print("Saved: deltaW_over_deltaE_scan.png")


if __name__ == "__main__":
    main()
