import os
import glob
import h5py
import numpy as np
import matplotlib.pyplot as plt
from scipy.constants import c

C_LIGHT = c

# ------------------------------------------------------------
# Utilities
# ------------------------------------------------------------
def find_dataset(h5, candidates):
    for p in candidates:
        if p in h5 and isinstance(h5[p], h5py.Dataset):
            return p
    return None


def align_z_power(z, power):
    power = np.squeeze(power)

    if power.ndim != 2:
        raise ValueError(f"Unexpected power dims={power.shape}")

    nz_p, nt = power.shape
    nz_z = len(z)

    # swapped axes case
    if nz_z == nt and nz_p != nz_z:
        power = power.T
        nz_p, nt = power.shape

    if nz_p == nz_z:
        return z, power

    # GENESIS off-by-one (very common)
    if abs(nz_p - nz_z) == 1:
        if nz_p > nz_z:
            power = power[1:, :]
        else:
            z = z[1:]
        return z, power

    raise ValueError(f"Cannot align z({nz_z}) and power({nz_p})")


def load_gain_curve(h5file):
    with h5py.File(h5file, "r") as h5:
        z_path = find_dataset(h5, ["Global/z", "Lattice/z", "Undulator/z", "Field/z"])
        s_path = find_dataset(h5, ["Global/s", "Time/s", "Beam/s", "Field/s"])
        p_path = find_dataset(h5, [
            "Field/power",
            "Field/power_t",
            "Field/power_vs_t",
            "Global/power",
            "Radiation/power",
        ])

        if z_path is None or s_path is None or p_path is None:
            raise RuntimeError(f"Missing datasets in {h5file}")

        z = np.array(h5[z_path][()]).astype(float).ravel()
        s = np.array(h5[s_path][()]).astype(float).ravel()
        power = np.array(h5[p_path][()]).astype(float)

    z, power = align_z_power(z, power)

    t = s / C_LIGHT
    dt = np.mean(np.diff(t))

    Erad = np.sum(power, axis=1) * dt
    return z, Erad


def find_shot_file(base, i):
    pats = [
        f"{base}/shot_{i}/outputs/built_in_10keV.out.h5",
        f"{base}/shot_{i}/built_in_10keV.out.h5",
    ]
    files = []
    for p in pats:
        files += glob.glob(p, recursive=True)
    if not files:
        return None
    files.sort(key=os.path.getmtime, reverse=True)
    return files[0]


def choose_reference_grid(z_list):
    lengths, counts = np.unique([len(z) for z in z_list], return_counts=True)
    L = lengths[np.argmax(counts)]
    candidates = [z for z in z_list if len(z) == L]
    return max(candidates, key=lambda zz: zz[-1])


def interp(z, E, z_ref):
    Emin, Emax = z[0], z[-1]
    out = np.full_like(z_ref, np.nan, dtype=float)
    m = (z_ref >= Emin) & (z_ref <= Emax)
    out[m] = np.interp(z_ref[m], z, E)
    return out


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    base_dir = "/home4/pal/kmoon/GENESIS/built_in_tests/SS_10keV_36fs/without_chirp/1st_UND_section"
    shots = range(1, 101)

    z_all, E_all, used = [], [], []

    for i in shots:
        f = find_shot_file(base_dir, i)
        if f is None:
            print(f"[WARN] shot_{i} not found")
            continue
        z, E = load_gain_curve(f)
        z_all.append(z)
        E_all.append(E)
        used.append(i)
        print(f"[OK] shot_{i} loaded (nz={len(z)})")
        print(f"last: z={z[-1]:.3f} m, E={E[-1]*1e3:.4f} mJ")

    if len(E_all) < 1:
        raise RuntimeError("Not enough shots")

    z_ref = choose_reference_grid(z_all)
    curves = np.vstack([interp(z, E, z_ref) for z, E in zip(z_all, E_all)])

    E_mean = np.nanmean(curves, axis=0)
    E_rms = np.nanstd(curves, axis=0)
    jitter = 100.0 * E_rms / E_mean

    # --------------------------------------------------------
    # Plot: Mean Energy (left) + RMS Jitter (right)
    # --------------------------------------------------------
    fig, ax1 = plt.subplots(figsize=(5, 4))

    ax1.plot(z_ref[:-2], E_mean[:-2]*1.e+3, color="tab:blue", lw=2, label="Mean pulse energy")
    ax1.set_xlabel("z (m)")
    ax1.set_xlim(0, 50)
    #ax1.set_ylim(0, 0.14)
    ax1.set_ylabel("Mean pulse energy (mJ)", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.grid(True)

    ## --- self-seeding chicane region shadow (from end of z_ref[:-2] to xlim max) ---
    #z_chicane = float(z_ref[-2])      # same as z_ref[:-2][-1]
    #xmax = ax1.get_xlim()[1]

    #ax1.axvspan(z_chicane, xmax, color="0.8", alpha=0.5,
    #            label="Self-seeding chicane region", zorder=0)

    ax2 = ax1.twinx()
    ax2.plot(z_ref[:-2], jitter[:-2], color="tab:red", lw=2, ls="--",
             label="RMS energy jitter")
    ax2.set_ylabel("RMS energy jitter (%)", color="tab:red")
    #ax2.set_ylim(0, 18)
    ax2.tick_params(axis="y", labelcolor="tab:red")

    # --- self-seeding chicane region shadow (from end of z_ref[:-2] to xlim max) ---
    z_chicane = float(z_ref[-2])      # same as z_ref[:-2][-1]
    xmax = ax1.get_xlim()[1]

    ax2.axvspan(z_chicane, xmax, color="0.8", alpha=0.5,
                label="SS chicane", zorder=0)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left")

    #plt.title("Gain curve and shot-to-shot energy jitter")
    plt.tight_layout()

    png = f"{base_dir}/gaincurve_energy_jitter_former.png"
    plt.savefig(png, dpi=300)
    plt.close(fig)

    print(f"\nSaved:\n  {png}")


if __name__ == "__main__":
    main()

