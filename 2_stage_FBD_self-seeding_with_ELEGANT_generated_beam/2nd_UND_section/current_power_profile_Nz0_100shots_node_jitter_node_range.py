import glob
import os

import h5py
import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# User settings
# ============================================================
BASE_DIR = (
    "/home4/pal/kmoon/GENESIS/ESS/ESS_191pC/head_horn/delay_0fs/2nd_UND_section"
)
SHOT_NUMBERS = range(1, 101)
ROOTNAME = "HH_10keV.out.h5"
NZ_INDEX = 0

# Axis limits. None means automatic scaling.
# One-sided limits such as (0.0, None) are allowed.
T_LIM_FS = (0.0, None)                 # Example: (0.0, 40.0)
I_LIM_KA = (0.0, 10.0)                  # Example: (0.0, 4.0)
P_LIM_MW = (0.0, 1.0e+6)                 # Example: (0.0, 20.0)

# Power-axis scale. Use "linear" or "log".
# Log scale masks zero-power samples. A nonpositive P_LIM_MW lower bound
# is automatically replaced by P_LOG_MIN_MW.
P_Y_SCALE = "log"                   # "linear" or "log"
P_LOG_MIN_MW = 1.0e-3                  # Positive lower floor for log plots

# Pulse-energy integration interval. None uses T_LIM_FS.
ENERGY_T_LIM_FS = None          # Example: (0.0, 40.0)

# FBD wake-node search interval in fs.
# The minimum-power sample is selected independently for each shot.
# Use None to search the full simulation window.
NODE_SEARCH_T_LIM_FS = (0.0, 100.0)

# If the minimum occurs at the first simulation sample, report its node time as 0 fs.
NODE_AT_WINDOW_START_IS_ZERO = True

# Plot and statistics controls.
PLOT_INDIVIDUAL_POWER = True
PLOT_INDIVIDUAL_CURRENT = False
INDIVIDUAL_POWER_ALPHA = 0.10
INDIVIDUAL_CURRENT_ALPHA = 0.05
INDIVIDUAL_LINEWIDTH = 0.8
STD_ALPHA = 0.28
MEAN_LINEWIDTH = 2.6
NODE_LINEWIDTH = 2.0
STD_DDOF = 0                    # 0: population std, 1: sample std
SHOW_STATS_BOX = True
FIGSIZE = (8.2, 7.0)
DPI = 300
GRID = True
SHOW_PLOT = False
PRINT_EACH_SHOT = False

# File and grid handling.
USE_RECURSIVE_FILE_SEARCH = True
STRICT_SHOT_COUNT = False
INTERPOLATE_MISMATCHED_TIME_GRIDS = True
TIME_GRID_ATOL_FS = 1.0e-9

OUTPUT_DIR = BASE_DIR
FIGURE_NAME = "FBD_seed_power_fluctuation_Nz0_100shots.png"
# ============================================================

C_LIGHT_M_PER_S = 299792458.0
FS_PER_S = 1.0e15
MW_FS_TO_UJ = 1.0e-3


def apply_limits(ax, xlim=None, ylim=None):
    """Apply optional one-sided or two-sided limits."""
    if xlim is not None:
        ax.set_xlim(left=xlim[0], right=xlim[1])
    if ylim is not None:
        ax.set_ylim(bottom=ylim[0], top=ylim[1])


def get_power_axis_settings():
    """Validate the power-axis scale and return its effective y limits."""
    scale = str(P_Y_SCALE).strip().lower()
    if scale not in {"linear", "log"}:
        raise ValueError('P_Y_SCALE must be either "linear" or "log"')

    if scale == "log":
        if not np.isfinite(P_LOG_MIN_MW) or P_LOG_MIN_MW <= 0.0:
            raise ValueError("P_LOG_MIN_MW must be a finite positive value")

    if P_LIM_MW is None:
        ylim = (P_LOG_MIN_MW, None) if scale == "log" else None
        return scale, ylim

    if len(P_LIM_MW) != 2:
        raise ValueError("P_LIM_MW must contain exactly two bounds")

    lower, upper = P_LIM_MW
    if scale == "log" and (lower is None or lower <= 0.0):
        lower = P_LOG_MIN_MW

    if scale == "log" and upper is not None and upper <= 0.0:
        raise ValueError("The upper P_LIM_MW bound must be positive for log scale")
    if lower is not None and upper is not None and upper <= lower:
        raise ValueError("The upper P_LIM_MW bound must exceed the lower bound")

    return scale, (lower, upper)


def power_values_for_plot(values, scale):
    """Mask nonpositive power values only when plotting on a log axis."""
    values = np.asarray(values, dtype=float)
    if scale == "log":
        return np.ma.masked_less_equal(values, 0.0)
    return values


def find_shot_file(shot_number):
    """Find one GENESIS HDF5 output file."""
    shot_dir = os.path.join(BASE_DIR, f"shot_{shot_number}")
    relative_dirs = ("latter/outputs", "latter", "outputs", "")
    files = []
    for relative_dir in relative_dirs:
        path = os.path.join(shot_dir, relative_dir, ROOTNAME)
        if os.path.isfile(path):
            files.append(path)
    if not files and USE_RECURSIVE_FILE_SEARCH and os.path.isdir(shot_dir):
        files = glob.glob(os.path.join(shot_dir, "**", ROOTNAME), recursive=True)
    return max(files, key=os.path.getmtime) if files else None


def select_nz_profile(dataset, name):
    """Select NZ_INDEX from a GENESIS profile dataset."""
    data = np.asarray(dataset, dtype=float).squeeze()
    if data.ndim == 1:
        if NZ_INDEX not in (0, -1):
            raise IndexError(f"{name} is 1D; use NZ_INDEX=0 or -1")
        return data, 0
    if data.ndim != 2:
        raise ValueError(f"Unexpected {name} shape: {data.shape}")
    index = NZ_INDEX if NZ_INDEX >= 0 else data.shape[0] + NZ_INDEX
    if not 0 <= index < data.shape[0]:
        raise IndexError(f"NZ_INDEX={NZ_INDEX} is invalid for {name}: {data.shape}")
    return data[index, :], index


def load_single_shot(h5_path):
    """Load t, current, and power at NZ_INDEX."""
    with h5py.File(h5_path, "r") as h5_file:
        s_m = np.asarray(h5_file["Global/s"][()], dtype=float).squeeze()
        current_a, current_index = select_nz_profile(
            h5_file["Beam/current"][()], "Beam/current"
        )
        power_w, power_index = select_nz_profile(
            h5_file["Field/power"][()], "Field/power"
        )
        if current_index != power_index:
            raise ValueError("Current and power resolve to different Nz indices")

        z_m = np.nan
        if "Lattice/zplot" in h5_file:
            zplot = np.asarray(h5_file["Lattice/zplot"][()]).squeeze()
            if zplot.ndim == 1 and current_index < zplot.size:
                z_m = float(zplot[current_index])

    t_fs = s_m / C_LIGHT_M_PER_S * FS_PER_S
    current_ka = np.asarray(current_a, dtype=float) * 1.0e-3
    power_mw = np.maximum(np.asarray(power_w, dtype=float), 0.0) * 1.0e-6
    if not (len(t_fs) == len(current_ka) == len(power_mw)):
        raise ValueError("Global/s, Beam/current, and Field/power lengths differ")

    valid = np.isfinite(t_fs)
    order = np.argsort(t_fs[valid])
    t_fs = t_fs[valid][order]
    current_ka = current_ka[valid][order]
    power_mw = power_mw[valid][order]
    t_fs, keep = np.unique(t_fs, return_index=True)
    return t_fs, current_ka[keep], power_mw[keep], current_index, z_m


def align_to_reference(t_ref, t_shot, profile, shot_number, name):
    """Interpolate only when grids differ; do not shift profiles."""
    same_grid = len(t_ref) == len(t_shot) and np.allclose(
        t_ref, t_shot, rtol=0.0, atol=TIME_GRID_ATOL_FS
    )
    if same_grid:
        return profile
    if not INTERPOLATE_MISMATCHED_TIME_GRIDS:
        raise ValueError(f"Time-grid mismatch at shot_{shot_number}: {name}")
    return np.interp(t_ref, t_shot, profile, left=np.nan, right=np.nan)


def load_all_shots():
    """Load valid shots onto the first valid shot time grid."""
    t_ref = None
    currents, powers = [], []
    used_shots, failed_shots, z_positions = [], [], []
    resolved_nz = None

    for shot_number in SHOT_NUMBERS:
        h5_path = find_shot_file(shot_number)
        if h5_path is None:
            failed_shots.append(shot_number)
            print(f"[WARN] shot_{shot_number}: HDF5 file not found")
            continue
        try:
            t_fs, current, power, nz_index, z_m = load_single_shot(h5_path)
            if t_ref is None:
                t_ref, resolved_nz = t_fs.copy(), nz_index
            currents.append(
                align_to_reference(t_ref, t_fs, current, shot_number, "current")
            )
            powers.append(
                align_to_reference(t_ref, t_fs, power, shot_number, "power")
            )
            used_shots.append(shot_number)
            z_positions.append(z_m)
            if PRINT_EACH_SHOT:
                print(f"[OK] shot_{shot_number}: {h5_path}")
        except Exception as exc:
            failed_shots.append(shot_number)
            print(f"[WARN] shot_{shot_number}: {exc}")

    if len(used_shots) < 2:
        raise RuntimeError("At least two valid shots are required")
    if STRICT_SHOT_COUNT and failed_shots:
        raise RuntimeError(f"Missing or invalid shots: {failed_shots}")

    current_stack = np.vstack(currents)
    power_stack = np.vstack(powers)
    common = np.all(np.isfinite(current_stack), axis=0)
    common &= np.all(np.isfinite(power_stack), axis=0)
    if np.count_nonzero(common) < 2:
        raise RuntimeError("No common time interval exists across all valid shots")

    return (
        t_ref[common], current_stack[:, common], power_stack[:, common],
        used_shots, np.asarray(z_positions, dtype=float), resolved_nz,
        failed_shots,
    )


def make_range_mask(t_fs, limits):
    """Create a mask for an optional one-sided time interval."""
    mask = np.isfinite(t_fs)
    if limits is None:
        return mask
    if len(limits) != 2:
        raise ValueError("A time interval must contain exactly two bounds")

    lower, upper = limits
    if lower is not None and upper is not None and upper <= lower:
        raise ValueError("The upper time bound must exceed the lower bound")
    if lower is not None:
        mask &= t_fs >= lower
    if upper is not None:
        mask &= t_fs <= upper
    return mask


def format_time_interval(limits):
    """Return a compact label for an optional time interval."""
    if limits is None:
        return "full simulation window"
    lower = "-inf" if limits[0] is None else f"{limits[0]:g}"
    upper = "+inf" if limits[1] is None else f"{limits[1]:g}"
    return f"[{lower}, {upper}] fs"


def summarize(values, relative=True):
    """Return mean, standard deviation, and optional relative deviation."""
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=STD_DDOF))
    ratio = 100.0 * std / mean if relative and mean != 0.0 else np.nan
    return mean, std, ratio


def calculate_metrics(t_fs, power_stack):
    """Calculate pulse energy and FBD wake-node timing statistics."""
    energy_limits = ENERGY_T_LIM_FS if ENERGY_T_LIM_FS is not None else T_LIM_FS
    energy_mask = make_range_mask(t_fs, energy_limits)
    if np.count_nonzero(energy_mask) < 2:
        raise ValueError("Not enough points in ENERGY_T_LIM_FS")

    # Avoid eager evaluation of a missing np.trapz fallback on NumPy 2.x.
    if hasattr(np, "trapezoid"):
        integrate = np.trapezoid
    elif hasattr(np, "trapz"):
        integrate = np.trapz
    else:
        raise AttributeError(
            "This NumPy installation provides neither trapezoid nor trapz"
        )

    pulse_energy_uj = integrate(
        power_stack[:, energy_mask], t_fs[energy_mask], axis=1
    ) * MW_FS_TO_UJ

    node_mask = make_range_mask(t_fs, NODE_SEARCH_T_LIM_FS)
    node_grid_indices = np.flatnonzero(node_mask)
    if node_grid_indices.size < 3:
        raise ValueError(
            "NODE_SEARCH_T_LIM_FS must contain at least three time samples"
        )

    # For each shot, choose the earliest minimum-power sample only inside
    # the user-defined node-search interval.
    node_power = power_stack[:, node_mask]
    local_node_indices = np.argmin(node_power, axis=1)
    global_node_indices = node_grid_indices[local_node_indices]
    node_time_fs = t_fs[global_node_indices].astype(float)

    if NODE_AT_WINDOW_START_IS_ZERO:
        at_first_simulation_sample = global_node_indices == 0
        node_time_fs[at_first_simulation_sample] = 0.0

    node_min_power_mw = power_stack[
        np.arange(power_stack.shape[0]), global_node_indices
    ]
    return {
        "pulse_energy_uj": pulse_energy_uj,
        "node_time_fs": node_time_fs,
        "node_min_power_mw": node_min_power_mw,
        "node_global_indices": global_node_indices,
    }


def make_plot(t_fs, current_stack, power_stack, shots, z_values, nz_index, metrics):
    """Plot current, power ensemble, and the mean FBD wake-node time."""
    current_mean = np.mean(current_stack, axis=0)
    current_std = np.std(current_stack, axis=0, ddof=STD_DDOF)
    power_mean = np.mean(power_stack, axis=0)
    power_std = np.std(power_stack, axis=0, ddof=STD_DDOF)
    power_scale, power_ylim = get_power_axis_settings()

    energy_mean, energy_std, energy_cv = summarize(metrics["pulse_energy_uj"])
    node_mean, node_jitter, _ = summarize(metrics["node_time_fs"], relative=False)
    node_search_label = format_time_interval(NODE_SEARCH_T_LIM_FS)

    fig, (ax_i, ax_p) = plt.subplots(
        2, 1, sharex=True, figsize=FIGSIZE, constrained_layout=True,
        gridspec_kw={"height_ratios": [1.0, 2.2]},
    )
    if power_scale == "log":
        ax_p.set_yscale("log", nonpositive="mask")
    else:
        ax_p.set_yscale("linear")

    if PLOT_INDIVIDUAL_CURRENT:
        for profile in current_stack:
            ax_i.plot(
                t_fs, profile, color="0.55", alpha=INDIVIDUAL_CURRENT_ALPHA,
                linewidth=INDIVIDUAL_LINEWIDTH,
            )
    ax_i.fill_between(
        t_fs, np.maximum(current_mean - current_std, 0.0),
        current_mean + current_std, color="tab:red", alpha=STD_ALPHA,
        linewidth=0.0, label=r"Current mean $\pm 1\sigma$",
    )
    ax_i.plot(
        t_fs, current_mean, color="tab:red", linewidth=MEAN_LINEWIDTH,
        label="Mean current",
    )
    ax_i.axvline(
        node_mean, color="tab:purple", linestyle=":",
        linewidth=NODE_LINEWIDTH, alpha=0.9,
    )
    ax_i.set_ylabel(r"$I$ (kA)")
    apply_limits(ax_i, ylim=I_LIM_KA)
    ax_i.legend(loc="upper left", framealpha=0.95)

    if PLOT_INDIVIDUAL_POWER:
        for index, profile in enumerate(power_stack):
            ax_p.plot(
                t_fs, power_values_for_plot(profile, power_scale),
                color="0.45", alpha=INDIVIDUAL_POWER_ALPHA,
                linewidth=INDIVIDUAL_LINEWIDTH, zorder=1,
                label="Individual shots" if index == 0 else None,
            )

    band_lower = np.maximum(power_mean - power_std, 0.0)
    band_upper = power_mean + power_std
    if power_scale == "log":
        band_where = band_upper > 0.0
        band_lower = np.maximum(band_lower, P_LOG_MIN_MW)
        band_upper = np.maximum(band_upper, P_LOG_MIN_MW)
    else:
        band_where = None

    ax_p.fill_between(
        t_fs, band_lower, band_upper, where=band_where,
        color="tab:orange", alpha=STD_ALPHA, linewidth=0.0,
        label=r"Shot-to-shot std: mean $\pm 1\sigma$", zorder=3,
    )
    ax_p.plot(
        t_fs, power_values_for_plot(power_mean, power_scale),
        color="tab:blue", linewidth=MEAN_LINEWIDTH,
        label="Mean power", zorder=4,
    )
    ax_p.axvline(
        node_mean, color="tab:purple", linestyle=":",
        linewidth=NODE_LINEWIDTH,
        label=(
            f"Mean FBD wake node in {node_search_label}: "
            f"{node_mean:.3g} fs"
        ),
        zorder=5,
    )
    ax_p.set_xlabel(r"$t$ (fs)")
    ax_p.set_ylabel(r"$P$ (MW)")
    apply_limits(ax_p, xlim=T_LIM_FS, ylim=power_ylim)
    ax_p.legend(loc="upper left", framealpha=0.95)

    if GRID:
        ax_i.grid(True, alpha=0.25)
        power_grid_which = "both" if power_scale == "log" else "major"
        ax_p.grid(True, which=power_grid_which, alpha=0.25)

    if SHOW_STATS_BOX:
        text = (
            f"Pulse energy: {energy_mean:.4g} +/- {energy_std:.3g} uJ "
            f"({energy_cv:.1f}%)\n"
            f"Node search: {node_search_label}\n"
            f"Mean FBD wake node: {node_mean:.3g} fs\n"
            f"Node-time jitter: {node_jitter:.3g} fs"
        )
        ax_p.text(
            0.985, 0.97, text, transform=ax_p.transAxes,
            ha="right", va="top", fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "0.7"},
        )

    finite_z = z_values[np.isfinite(z_values)]
    z_text = f", z = {np.mean(finite_z):.4f} m" if finite_z.size else ""
    fig.suptitle(
        "FBD-filtered seed at the second-undulator entrance\n"
        f"Nz = {nz_index}{z_text}; {len(shots)} GENESIS shots"
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, FIGURE_NAME)
    fig.savefig(output_path, dpi=DPI, bbox_inches="tight")
    if SHOW_PLOT:
        plt.show()
    else:
        plt.close(fig)
    return output_path


def main():
    data = load_all_shots()
    t_fs, current_stack, power_stack, shots, z_values, nz_index, failed = data
    metrics = calculate_metrics(t_fs, power_stack)
    output_path = make_plot(
        t_fs, current_stack, power_stack, shots, z_values, nz_index, metrics
    )

    energy_mean, energy_std, energy_cv = summarize(metrics["pulse_energy_uj"])
    node_mean, node_jitter, _ = summarize(metrics["node_time_fs"], relative=False)
    zero_node_count = int(np.count_nonzero(metrics["node_global_indices"] == 0))

    print("\n================ FBD SEED SUMMARY ================")
    print(f"Requested shots         : {len(list(SHOT_NUMBERS))}")
    print(f"Used shots              : {len(shots)}")
    print(f"Failed shots            : {len(failed)}")
    if failed:
        print(f"Failed shot numbers     : {failed}")
    power_scale, power_ylim = get_power_axis_settings()
    print(f"Resolved Nz index       : {nz_index}")
    print(f"Power-axis scale        : {power_scale}")
    print(f"Effective P limits      : {power_ylim}")
    print(f"Pulse energy            : {energy_mean:.6g} +/- {energy_std:.6g} uJ")
    print(f"Energy fluctuation      : {energy_cv:.3f} %")
    print(f"Node search interval    : {format_time_interval(NODE_SEARCH_T_LIM_FS)}")
    print(f"Mean FBD wake-node time : {node_mean:.6g} fs")
    print(f"Node-time jitter        : {node_jitter:.6g} fs")
    print(f"Nodes assigned to 0 fs  : {zero_node_count} / {len(shots)}")
    print(f"Saved figure            : {os.path.abspath(output_path)}")
    print("==================================================\n")


if __name__ == "__main__":
    main()
