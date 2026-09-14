import os
import glob
import h5py
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from multiprocessing import Pool, cpu_count


# ============================================================
# User settings
# ============================================================
base_dir = "/home4/pal/kmoon/GENESIS/built_in_tests/scanning_duration/5keV/0.26fs_Ib_5kA_emitx_0.3um"
shots = range(1, 61)
rootname = "built_in_5keV.out.h5"

WIDTH_MIN_eV = 0.01
WIDTH_MAX_eV = 10.0
N_WIDTH = 1000

XLIM = (0.0, WIDTH_MAX_eV)
ZLIM = None
CLIM = (0.0, 1.0)

CENTER_MODE = "mean_fit"   # "mean_fit" or "peak"
SAVE_NPY = True

N_PROC = max(cpu_count() - 2, 1)
CHUNKSIZE = 4

MIN_SPEC_SUM = 0.0
MIN_VALID_POINTS_FOR_FIT = 5


# ============================================================
# Global arrays for worker processes
# ============================================================
G_FREQ = None
G_SPECS = None
G_WIDTHS = None
G_Z_AXIS = None


# ============================================================
# Utilities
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
    raise KeyError(f"None of these datasets found: {paths}")


def gaussian(x, A, x0, sigma, offset):
    return A * np.exp(-0.5 * ((x - x0) / sigma) ** 2) + offset


def fit_center(freq, spec):
    good = np.isfinite(freq) & np.isfinite(spec)

    if np.count_nonzero(good) < MIN_VALID_POINTS_FOR_FIT:
        return np.nan

    x = freq[good]
    y = spec[good]

    ymax = np.nanmax(y)
    if not np.isfinite(ymax) or ymax <= 0:
        return np.nan

    x0 = x[np.nanargmax(y)]
    A0 = ymax
    sigma0 = max((x[-1] - x[0]) / 10.0, 1.0e-12)

    try:
        popt, _ = curve_fit(
            gaussian,
            x,
            y,
            p0=[A0, x0, sigma0, 0.0],
            maxfev=20000,
        )
        return popt[1]
    except Exception:
        return x0


def safe_nanmean(arr, axis=0):
    valid_count = np.sum(np.isfinite(arr), axis=axis)
    summed = np.nansum(arr, axis=axis)

    out = np.full_like(summed, np.nan, dtype=float)
    good = valid_count > 0
    out[good] = summed[good] / valid_count[good]
    return out


def load_all_shots():
    specs = []
    z_axis = None
    freq_ref = None
    used = []

    for i in shots:
        f = find_shot_file(base_dir, i, rootname)

        if f is None:
            print(f"[skip] shot_{i}: file not found")
            continue

        with h5py.File(f, "r") as h5:
            freq = get_dataset(h5, ["Global/frequency"]).ravel()
            z = get_dataset(h5, ["Lattice/zplot", "Global/zplot", "Lattice/z"]).ravel()
            inten = get_dataset(h5, ["Field/intensity-farfield"])
            phase = get_dataset(h5, ["Field/phase-farfield"])
            energy = get_dataset(h5, ["Field/Global/energy"]).ravel()

        if freq_ref is None:
            freq_ref = freq
            z_axis = z
        else:
            if len(freq) != len(freq_ref) or np.nanmax(np.abs(freq - freq_ref)) > 1.0e-9:
                raise ValueError(f"Frequency grid mismatch at shot_{i}")
            if len(z) != len(z_axis):
                raise ValueError(f"z grid mismatch at shot_{i}")

        field = np.sqrt(np.maximum(inten, 0.0)) * np.exp(1j * phase)
        spec = np.abs(np.fft.fftshift(np.fft.fft(field, axis=1), axes=1)) ** 2

        df = freq[1] - freq[0]
        spec_sum = np.sum(spec, axis=1)

        norm = np.full(spec_sum.shape, np.nan, dtype=float)
        good = (
            np.isfinite(spec_sum)
            & np.isfinite(energy)
            & (spec_sum > MIN_SPEC_SUM)
            & (spec_sum > 0.0)
            & (energy > 0.0)
        )

        norm[good] = energy[good] * 1.0e6 / spec_sum[good] / df
        spec = spec * norm[:, None]

        specs.append(spec.astype(np.float32))
        used.append(i)

    if len(specs) < 2:
        raise RuntimeError("Need at least two valid shots.")

    specs = np.array(specs, dtype=np.float32)

    print(f"Loaded shots: {len(used)}")
    print(f"specs shape : {specs.shape} = [shot, z, frequency]")
    print(f"z range     : {z_axis[0]:.6f} to {z_axis[-1]:.6f} m")
    print(f"freq range  : {freq_ref[0]:.6f} to {freq_ref[-1]:.6f} eV")
    print(f"N_PROC      : {N_PROC}")

    return freq_ref, z_axis, specs


def init_worker(freq, specs, widths, z_axis):
    global G_FREQ, G_SPECS, G_WIDTHS, G_Z_AXIS
    G_FREQ = freq
    G_SPECS = specs
    G_WIDTHS = widths
    G_Z_AXIS = z_axis


def compute_one_z(iz):
    freq = G_FREQ
    specs = G_SPECS
    widths = G_WIDTHS

    nshot = specs.shape[0]
    row = np.full(len(widths), np.nan, dtype=np.float64)

    mean_spec = safe_nanmean(specs[:, iz, :], axis=0)

    if CENTER_MODE == "mean_fit":
        center = fit_center(freq, mean_spec)
    elif CENTER_MODE == "peak":
        if np.all(~np.isfinite(mean_spec)):
            center = np.nan
        else:
            ymax = np.nanmax(mean_spec)
            center = freq[np.nanargmax(mean_spec)] if np.isfinite(ymax) and ymax > 0 else np.nan
    else:
        raise ValueError("CENTER_MODE must be 'mean_fit' or 'peak'")

    if not np.isfinite(center):
        return iz, row, center

    # Precompute cumulative spectral integrals for fast window integration.
    # specs_z shape: [shot, frequency]
    specs_z = specs[:, iz, :].astype(np.float64)

    finite = np.isfinite(specs_z)
    specs_z = np.where(finite, specs_z, 0.0)

    # Cumulative trapezoid integral along frequency.
    dfreq = np.diff(freq)
    trap = 0.5 * (specs_z[:, 1:] + specs_z[:, :-1]) * dfreq[None, :]
    csum = np.zeros((nshot, len(freq)), dtype=np.float64)
    csum[:, 1:] = np.cumsum(trap, axis=1)

    for iw, width in enumerate(widths):
        half = width / 2.0
        lo = center - half
        hi = center + half

        if hi <= freq[0] or lo >= freq[-1]:
            continue

        i0 = np.searchsorted(freq, lo, side="left")
        i1 = np.searchsorted(freq, hi, side="right") - 1

        if i1 <= i0 or i0 < 0 or i1 >= len(freq):
            continue

        vals = (csum[:, i1] - csum[:, i0]) / width
        vals = vals[np.isfinite(vals)]

        if len(vals) < 2:
            continue

        mean_val = np.mean(vals)
        std_val = np.std(vals)

        if mean_val != 0 and np.isfinite(mean_val):
            row[iw] = std_val / mean_val

    return iz, row, center


# ============================================================
# Main
# ============================================================
def main():
    freq, z_axis, specs = load_all_shots()
    widths = np.linspace(WIDTH_MIN_eV, WIDTH_MAX_eV, N_WIDTH)

    nz = specs.shape[1]
    fluct_map = np.full((nz, len(widths)), np.nan, dtype=np.float64)
    center_list = np.full(nz, np.nan, dtype=np.float64)

    tasks = list(range(nz))

    with Pool(
        processes=N_PROC,
        initializer=init_worker,
        initargs=(freq, specs, widths, z_axis),
    ) as pool:
        for count, result in enumerate(pool.imap_unordered(compute_one_z, tasks, chunksize=CHUNKSIZE), start=1):
            iz, row, center = result
            fluct_map[iz, :] = row
            center_list[iz] = center

            if count % 20 == 0 or count == nz:
                print(f"processed {count}/{nz} z slices")

    if SAVE_NPY:
        np.save(os.path.join(base_dir, "deltaW_over_deltaE_waterfall.npy"), fluct_map)
        np.save(os.path.join(base_dir, "filtering_widths_eV.npy"), widths)
        np.save(os.path.join(base_dir, "z_axis_m.npy"), z_axis)
        np.save(os.path.join(base_dir, "spectrum_centers_eV.npy"), center_list)

    fig, ax = plt.subplots(figsize=(8, 6))

    extent = [widths[0], widths[-1], z_axis[0], z_axis[-1]]

    im = ax.imshow(
        fluct_map,
        origin="lower",
        aspect="auto",
        extent=extent,
        interpolation="nearest",
    )

    if CLIM is not None:
        im.set_clim(*CLIM)

    if XLIM is not None:
        ax.set_xlim(*XLIM)

    if ZLIM is not None:
        ax.set_ylim(*ZLIM)

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label(r"$\Delta W/\Delta E$ std / mean")

    ax.set_xlabel(r"Filtering width $\Delta E$ (eV)")
    ax.set_ylabel("z (m)")
    ax.set_title("Fluctuation vs filtering width and z")

    plt.tight_layout()

    out_png = os.path.join(base_dir, "deltaW_over_deltaE_waterfall.png")
    plt.savefig(out_png, dpi=300)
    plt.close()

    print(f"Saved: {out_png}")


if __name__ == "__main__":
    main()
