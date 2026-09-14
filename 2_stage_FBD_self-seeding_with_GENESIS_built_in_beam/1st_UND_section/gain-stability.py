import os
import glob
import h5py
import numpy as np
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# User parameters
# ------------------------------------------------------------
BASE_DIR = "/home4/pal/kmoon/GENESIS/built_in_tests/SS_10keV_36fs/without_chirp/1st_UND_section"
H5_NAME = "built_in_10keV.out.h5"
SHOTS = range(1, 61)

# Use 1e6 for uJ, 1e3 for mJ.
ENERGY_SCALE = 1e6
ENERGY_UNIT = "uJ"

# Mean pulse energy y-axis limit.
# Use None for automatic scaling.
ENERGY_Y_LIM = (1.0e-3, 1.0e4)   # uJ

X_LIM = (0.0, 50.0)
DROP_LAST_N = 2

OUTPUT_NAME = "gaincurve_energy_jitter_curvature.png"

# Analysis controls
SEARCH_Z_MIN = 5.0
SEARCH_Z_MAX = None
MIN_REL_ENERGY_FOR_ANALYSIS = 1.0e-7

DERIV_GRID_N = 2000
SMOOTH_SIGMA_PTS = 5.0

# Lattice definition
DR1_L = 0.43905
DR2_L = 0.48095
QUAD_L = 0.13000
LAMBDA_U = 0.026000
NWIG = 192
N_FODO = 4


# ------------------------------------------------------------
# Basic utilities
# ------------------------------------------------------------
def align_z_energy(z, energy):
    z = np.asarray(z, dtype=float).ravel()
    energy = np.asarray(energy, dtype=float).ravel()

    if len(z) == len(energy):
        return z, energy

    if abs(len(z) - len(energy)) == 1:
        if len(energy) > len(z):
            energy = energy[1:]
        else:
            z = z[1:]
        return z, energy

    raise ValueError(f"Cannot align z({len(z)}) and energy({len(energy)})")


def load_gain_curve(h5file):
    with h5py.File(h5file, "r") as hid:
        z = hid["Lattice"]["zplot"][()]
        energy = hid["Field"]["Global"]["energy"][()] * ENERGY_SCALE

    z, energy = align_z_energy(z, energy)
    return z, energy


def find_shot_file(base_dir, shot_id):
    patterns = [
        os.path.join(base_dir, f"shot_{shot_id}", "outputs", H5_NAME),
        os.path.join(base_dir, f"shot_{shot_id}", H5_NAME),
    ]

    files = []
    for pattern in patterns:
        files += glob.glob(pattern)

    if not files:
        return None

    files.sort(key=os.path.getmtime, reverse=True)
    return files[0]


def choose_reference_grid(z_list):
    lengths, counts = np.unique([len(z) for z in z_list], return_counts=True)
    target_length = lengths[np.argmax(counts)]
    candidates = [z for z in z_list if len(z) == target_length]
    return max(candidates, key=lambda zz: zz[-1])


def interp_to_ref(z, energy, z_ref):
    out = np.full_like(z_ref, np.nan, dtype=float)
    mask = (z_ref >= z[0]) & (z_ref <= z[-1])
    out[mask] = np.interp(z_ref[mask], z, energy)
    return out


def gaussian_smooth(y, sigma_pts):
    if sigma_pts <= 0:
        return y.copy()

    radius = int(np.ceil(4.0 * sigma_pts))
    radius = max(radius, 1)

    x = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (x / sigma_pts) ** 2)
    kernel /= np.sum(kernel)

    y_pad = np.pad(y, radius, mode="edge")
    return np.convolve(y_pad, kernel, mode="valid")


def zero_crossings(x, y, valid):
    zeros = []

    for i in range(len(y) - 1):
        if not (valid[i] and valid[i + 1]):
            continue

        y0 = y[i]
        y1 = y[i + 1]

        if not (np.isfinite(y0) and np.isfinite(y1)):
            continue

        if y0 == 0.0:
            zeros.append(x[i])
        elif y0 * y1 < 0.0:
            x0 = x[i]
            x1 = x[i + 1]
            x_zero = x0 - y0 * (x1 - x0) / (y1 - y0)
            zeros.append(x_zero)

    return np.asarray(zeros, dtype=float)


def unique_legend(ax, extra_axes=None, loc="upper left"):
    handles, labels = ax.get_legend_handles_labels()

    if extra_axes is not None:
        for extra_ax in extra_axes:
            h, l = extra_ax.get_legend_handles_labels()
            handles += h
            labels += l

    unique = {}
    for h, l in zip(handles, labels):
        if l not in unique:
            unique[l] = h

    ax.legend(unique.values(), unique.keys(), loc=loc)


# ------------------------------------------------------------
# Lattice / undulator utilities
# ------------------------------------------------------------
def build_undulator_spans():
    und_l = LAMBDA_U * NWIG
    spans = []

    zpos = 0.0

    for _ in range(N_FODO):
        start = zpos
        end = start + und_l
        spans.append((start, end))

        zpos = end + DR1_L + QUAD_L + DR2_L

        start = zpos
        end = start + und_l
        spans.append((start, end))

        zpos = end + DR1_L + QUAD_L + DR2_L

    return spans, zpos


def mask_from_spans(z, spans):
    mask = np.zeros_like(z, dtype=bool)

    for start, end in spans:
        mask |= (z >= start) & (z <= end)

    return mask


def physical_to_active_undulator_z(z, spans):
    z = np.asarray(z, dtype=float)
    s = np.full_like(z, np.nan, dtype=float)

    offset = 0.0

    for start, end in spans:
        length = end - start
        mask = (z >= start) & (z <= end)
        s[mask] = offset + (z[mask] - start)
        offset += length

    return s


def active_to_physical_z(s, spans):
    s = np.asarray(s, dtype=float)
    z = np.full_like(s, np.nan, dtype=float)

    offset = 0.0

    for start, end in spans:
        length = end - start
        mask = (s >= offset) & (s <= offset + length)
        z[mask] = start + (s[mask] - offset)
        offset += length

    return z


def plot_segmented_by_undulator(ax, z, y, spans, label=None, **kwargs):
    first = True

    for start, end in spans:
        mask = (z >= start) & (z <= end)

        if np.count_nonzero(mask) < 2:
            continue

        ax.plot(
            z[mask],
            y[mask],
            label=label if first else None,
            **kwargs,
        )
        first = False


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    und_spans, lattice_end = build_undulator_spans()

    z_all = []
    energy_all = []
    used_shots = []

    for shot_id in SHOTS:
        h5file = find_shot_file(BASE_DIR, shot_id)

        if h5file is None:
            print(f"[WARN] shot_{shot_id} not found")
            continue

        z, energy = load_gain_curve(h5file)

        z_all.append(z)
        energy_all.append(energy)
        used_shots.append(shot_id)

        print(
            f"[OK] shot_{shot_id} loaded: "
            f"nz={len(z)}, final E={energy[-1]:.6e} {ENERGY_UNIT}"
        )

    if len(energy_all) < 2:
        raise RuntimeError("Need at least two shots for RMS jitter calculation.")

    z_ref = choose_reference_grid(z_all)

    curves = np.vstack([
        interp_to_ref(z, energy, z_ref)
        for z, energy in zip(z_all, energy_all)
    ])

    energy_mean = np.nanmean(curves, axis=0)
    energy_rms = np.nanstd(curves, axis=0)

    energy_floor = max(np.nanmax(energy_mean) * 1.0e-15, 1.0e-300)
    energy_mean_safe = np.clip(energy_mean, energy_floor, None)

    jitter = 100.0 * energy_rms / energy_mean_safe

    if DROP_LAST_N > 0:
        z_plot = z_ref[:-DROP_LAST_N]
        energy_plot = energy_mean_safe[:-DROP_LAST_N]
        jitter_plot = jitter[:-DROP_LAST_N]
        z_chicane = float(z_ref[-DROP_LAST_N])
    else:
        z_plot = z_ref
        energy_plot = energy_mean_safe
        jitter_plot = jitter
        z_chicane = float(und_spans[-1][1])

    search_z_max = z_chicane if SEARCH_Z_MAX is None else SEARCH_Z_MAX

    # --------------------------------------------------------
    # UND-only data for jitter peak and curvature analysis
    # --------------------------------------------------------
    und_mask = mask_from_spans(z_plot, und_spans)

    peak_mask = (
        und_mask
        & np.isfinite(jitter_plot)
        & np.isfinite(energy_plot)
        & (z_plot >= SEARCH_Z_MIN)
        & (z_plot <= search_z_max)
        & (energy_plot >= MIN_REL_ENERGY_FOR_ANALYSIS * np.nanmax(energy_plot))
    )

    if np.count_nonzero(peak_mask) < 1:
        raise RuntimeError("No valid points for jitter peak search.")

    peak_indices = np.where(peak_mask)[0]
    peak_local_index = np.nanargmax(jitter_plot[peak_indices])
    peak_index = peak_indices[peak_local_index]

    z_jitter_peak = z_plot[peak_index]
    jitter_peak = jitter_plot[peak_index]

    # --------------------------------------------------------
    # Compute d2 ln(<E>) / dz_U^2 in active undulator coordinate
    # --------------------------------------------------------
    active_z = physical_to_active_undulator_z(z_plot, und_spans)

    deriv_mask = (
        und_mask
        & np.isfinite(active_z)
        & np.isfinite(energy_plot)
        & (energy_plot > 0.0)
        & (z_plot >= SEARCH_Z_MIN)
        & (z_plot <= search_z_max)
        & (energy_plot >= MIN_REL_ENERGY_FOR_ANALYSIS * np.nanmax(energy_plot))
    )

    if np.count_nonzero(deriv_mask) < 10:
        raise RuntimeError("Not enough UND-region points for derivative analysis.")

    z_und = z_plot[deriv_mask]
    s_und = active_z[deriv_mask]
    ln_energy_und = np.log(energy_plot[deriv_mask])

    order = np.argsort(s_und)
    s_und = s_und[order]
    z_und = z_und[order]
    ln_energy_und = ln_energy_und[order]

    s_und, unique_idx = np.unique(s_und, return_index=True)
    z_und = z_und[unique_idx]
    ln_energy_und = ln_energy_und[unique_idx]

    s_grid = np.linspace(s_und[0], s_und[-1], DERIV_GRID_N)
    ln_energy_grid = np.interp(s_grid, s_und, ln_energy_und)
    ln_energy_smooth = gaussian_smooth(ln_energy_grid, SMOOTH_SIGMA_PTS)

    dlnE_ds = np.gradient(ln_energy_smooth, s_grid)
    d2lnE_ds2 = np.gradient(dlnE_ds, s_grid)

    z_grid = active_to_physical_z(s_grid, und_spans)
    energy_grid = np.exp(ln_energy_grid)

    valid_zero = (
        np.isfinite(z_grid)
        & np.isfinite(d2lnE_ds2)
        & (z_grid >= SEARCH_Z_MIN)
        & (z_grid <= search_z_max)
        & (energy_grid >= MIN_REL_ENERGY_FOR_ANALYSIS * np.nanmax(energy_plot))
    )

    s_zero_all = zero_crossings(s_grid, d2lnE_ds2, valid_zero)
    z_zero_all = active_to_physical_z(s_zero_all, und_spans)

    z_zero_all = z_zero_all[np.isfinite(z_zero_all)]

    if len(z_zero_all) > 0:
        best_zero_index = np.argmin(np.abs(z_zero_all - z_jitter_peak))
        z_curv_zero = z_zero_all[best_zero_index]
        dz_match = abs(z_curv_zero - z_jitter_peak)
    else:
        z_curv_zero = None
        dz_match = None

    # --------------------------------------------------------
    # Print summary
    # --------------------------------------------------------
    print("\n==== Analysis result ====")
    print(f"Used shots: {len(used_shots)}")
    print(f"SS chicane start: {z_chicane:.6f} m")
    print(f"Jitter peak: z = {z_jitter_peak:.6f} m, jitter = {jitter_peak:.6f} %")

    if z_curv_zero is not None:
        print(f"Nearest d2 ln<E>/dz_U^2 = 0: z = {z_curv_zero:.6f} m")
        print(f"Difference: |dz| = {dz_match:.6f} m")
    else:
        print("[WARN] No zero crossing of d2 ln<E>/dz_U^2 was found.")

    print("\nAll zero-crossing candidates in UND region:")
    if len(z_zero_all) > 0:
        for zz in z_zero_all:
            print(f"  z = {zz:.6f} m")
    else:
        print("  None")

    # --------------------------------------------------------
    # Plot
    # --------------------------------------------------------
    fig, (ax1, ax3) = plt.subplots(
        2,
        1,
        figsize=(7.0, 6.0),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0]},
    )

    ax1.plot(
        z_plot,
        energy_plot,
        color="tab:blue",
        lw=2,
        label="Mean pulse energy",
    )

    ax1.set_yscale("log")
    
    if ENERGY_Y_LIM is not None:
        ymin, ymax = ENERGY_Y_LIM

        if ymin <= 0.0 or ymax <= 0.0:
            raise ValueError("ENERGY_Y_LIM must be positive for log scale.")

        ax1.set_ylim(ymin, ymax)

    ax1.set_ylabel(f"Mean pulse energy ({ENERGY_UNIT})", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.grid(True, which="both")

    ax2 = ax1.twinx()

    ax2.plot(
        z_plot,
        jitter_plot,
        color="tab:red",
        lw=2,
        ls="--",
        label="RMS energy jitter",
    )

    ax2.set_ylabel("RMS energy jitter (%)", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")

    ax1.axvspan(
        z_chicane,
        X_LIM[1],
        color="0.8",
        alpha=0.5,
        label="SS chicane",
        zorder=0,
    )

    ax1.axvline(
        z_jitter_peak,
        color="black",
        ls=":",
        lw=2,
        label="Jitter peak",
    )

    if z_curv_zero is not None:
        ax1.axvline(
            z_curv_zero,
            color="tab:green",
            ls="-.",
            lw=2,
            label=r"$d^2\ln\langle E\rangle/dz_U^2=0$",
        )

    unique_legend(ax1, extra_axes=[ax2], loc="upper left")

    ax3.axhline(0.0, color="0.2", lw=1)

    plot_segmented_by_undulator(
        ax3,
        z_grid,
        d2lnE_ds2,
        und_spans,
        label=r"$d^2\ln\langle E\rangle/dz_U^2$ in UND",
        color="tab:purple",
        lw=1.8,
    )

    #for zz in z_zero_all:
    #    ax3.axvline(
    #        zz,
    #        color="0.6",
    #        ls=":",
    #        lw=1,
    #    )

    ax3.axvline(
        z_jitter_peak,
        color="black",
        ls=":",
        lw=2,
        label="Jitter peak",
    )

    if z_curv_zero is not None:
        ax3.axvline(
            z_curv_zero,
            color="tab:green",
            ls="-.",
            lw=2,
            label="Selected zero crossing",
        )

    ax3.axvspan(
        z_chicane,
        X_LIM[1],
        color="0.8",
        alpha=0.5,
        label="SS chicane",
        zorder=0,
    )

    ax3.set_xlabel("z (m)")
    ax3.set_ylabel(r"$d^2\ln\langle E\rangle/dz_U^2$")
    ax3.grid(True)
    ax3.set_xlim(*X_LIM)

    unique_legend(ax3, loc="upper left")

    plt.tight_layout()

    out_png = os.path.join(BASE_DIR, OUTPUT_NAME)
    plt.savefig(out_png, dpi=300)
    plt.close(fig)

    print(f"\nSaved:\n  {out_png}")


if __name__ == "__main__":
    main()
