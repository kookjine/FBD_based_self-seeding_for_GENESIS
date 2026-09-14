import glob
import os

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.constants import c

# ============================================================
# User settings
# ============================================================
BASE_DIR = (
    "/home4/pal/kmoon/GENESIS/built_in_tests/SS_10keV_36fs/"
    "without_chirp/2nd_UND_section_20MeV"
)
ROOTNAME = "built_in_10keV.out.h5"
SHOT_START = 1
SHOT_END = 100

# Replace these example limits with the physical regions in the data.
s_end      = 1.920557e-05
slen       = 2.880836e-5
t_wake_max = s_end / c * 1.e+15
t_SASE_max = slen / c * 1.e+15
FBD_WAKE_T_RANGE_FS = (0.0, t_wake_max)
DIFFRACTION_FREE_SASE_T_RANGE_FS = (t_wake_max, t_SASE_max)

# A case can contain multiple disjoint time intervals.
TIME_CASES = [
    {
        "label": "FBD wake only",
        "intervals_fs": [FBD_WAKE_T_RANGE_FS],
        "linestyle": "--",
    },
    {
        "label": "FBD wake + diffraction-free SASE",
        "intervals_fs": [
            FBD_WAKE_T_RANGE_FS,
            DIFFRACTION_FREE_SASE_T_RANGE_FS,
        ],
        "linestyle": "-",
    },
]

Z_LIM_M = (0.0, 80.0)
ENERGY_YLIM_MJ = (0,2.0)
JITTER_YLIM_PERCENT = (0,100)
DROP_LAST_Z_POINTS = 2
STD_DDOF = 0
REQUIRE_FULL_TIME_WINDOW = True

FIGSIZE = (7.2, 5.8)
DPI = 300
SAVE_NAME = "gaincurve_energy_jitter_time_regions.png"
SHOW_PLOT = False

# Individual-shot overlay settings.
# All valid shots are plotted for the full FBD wake + diffraction-free SASE case.
PLOT_INDIVIDUAL_SHOTS = True
INDIVIDUAL_SHOT_CASE = "FBD wake + diffraction-free SASE"
INDIVIDUAL_SHOT_COLOR = "0.70"
INDIVIDUAL_SHOT_ALPHA = 0.22
INDIVIDUAL_SHOT_LINEWIDTH = 0.65

# Legend settings. The anchor uses axes coordinates, so the legend stays inside.
LEGEND_LOC = "upper center"
LEGEND_BBOX_TO_ANCHOR = (0.5, 0.98)
LEGEND_FONT_SIZE = 8.5
LEGEND_TITLE_FONT_SIZE = 9.0
LEGEND_FRAME_ALPHA = 0.95
# ============================================================


def trapezoid_integral(y, x, axis=-1):
    if hasattr(np, "trapezoid"):
        return np.trapezoid(y, x, axis=axis)
    return np.trapz(y, x, axis=axis)


def find_dataset(h5, candidates):
    for path in candidates:
        if path in h5 and isinstance(h5[path], h5py.Dataset):
            return path
    return None


def normalize_intervals(intervals):
    cleaned = []
    for left, right in intervals:
        left, right = float(left), float(right)
        if not np.isfinite(left) or not np.isfinite(right) or right <= left:
            raise ValueError(f"Invalid time interval: {(left, right)}")
        cleaned.append((left, right))
    if not cleaned:
        raise ValueError("At least one time interval is required")

    cleaned.sort()
    merged = [cleaned[0]]
    for left, right in cleaned[1:]:
        old_left, old_right = merged[-1]
        if left <= old_right:
            merged[-1] = (old_left, max(old_right, right))
        else:
            merged.append((left, right))
    return merged


def interval_text(intervals):
    return " + ".join(f"{left:g}-{right:g} fs" for left, right in intervals)


def align_z_power(z_m, power_w):
    z_m = np.asarray(z_m, dtype=float).ravel()
    power_w = np.squeeze(np.asarray(power_w, dtype=float))
    if power_w.ndim != 2:
        raise ValueError(f"Unexpected power shape: {power_w.shape}")

    if power_w.shape[1] == z_m.size and power_w.shape[0] != z_m.size:
        power_w = power_w.T
    if power_w.shape[0] == z_m.size:
        pass
    elif power_w.shape[0] == z_m.size + 1:
        power_w = power_w[1:, :]
    elif z_m.size == power_w.shape[0] + 1:
        z_m = z_m[1:]
    else:
        raise ValueError(f"Cannot align z {z_m.shape} and power {power_w.shape}")

    order = np.argsort(z_m)
    z_m, power_w = z_m[order], power_w[order, :]
    z_m, keep = np.unique(z_m, return_index=True)
    return z_m, power_w[keep, :]


def power_at_time(t_fs, power_w, query_fs):
    if query_fs <= t_fs[0]:
        return power_w[:, 0]
    if query_fs >= t_fs[-1]:
        return power_w[:, -1]
    upper = int(np.searchsorted(t_fs, query_fs, side="right"))
    lower = upper - 1
    weight = (query_fs - t_fs[lower]) / (t_fs[upper] - t_fs[lower])
    return (1.0 - weight) * power_w[:, lower] + weight * power_w[:, upper]


def integrate_intervals(power_w, t_fs, intervals):
    energy_j = np.zeros(power_w.shape[0], dtype=float)
    used = []
    for requested_left, requested_right in normalize_intervals(intervals):
        if REQUIRE_FULL_TIME_WINDOW and (
            requested_left < t_fs[0] or requested_right > t_fs[-1]
        ):
            raise ValueError(
                f"Interval {(requested_left, requested_right)} fs is outside "
                f"the data range {(t_fs[0], t_fs[-1])} fs"
            )

        left = max(requested_left, float(t_fs[0]))
        right = min(requested_right, float(t_fs[-1]))
        if right <= left:
            continue

        inside = (t_fs > left) & (t_fs < right)
        t_part = np.concatenate(([left], t_fs[inside], [right])) * 1.0e-15
        p_part = np.concatenate(
            (
                power_at_time(t_fs, power_w, left)[:, None],
                power_w[:, inside],
                power_at_time(t_fs, power_w, right)[:, None],
            ),
            axis=1,
        )
        energy_j += trapezoid_integral(p_part, t_part, axis=1)
        used.append((left, right))

    if not used:
        raise ValueError(f"No interval overlaps {t_fs[0]:g}-{t_fs[-1]:g} fs")
    return energy_j, used


def load_shot(h5file):
    with h5py.File(h5file, "r") as h5:
        z_path = find_dataset(
            h5,
            ["Global/z", "Global/zplot", "Lattice/zplot", "Lattice/z",
             "Undulator/z", "Field/z"],
        )
        s_path = find_dataset(h5, ["Global/s", "Time/s", "Beam/s", "Field/s"])
        p_path = find_dataset(
            h5,
            ["Field/power", "Field/power_t", "Field/power_vs_t",
             "Global/power", "Radiation/power"],
        )
        if z_path is None or s_path is None or p_path is None:
            raise RuntimeError("Required z, s, or power dataset is missing")
        z_m = np.asarray(h5[z_path][()], dtype=float).ravel()
        s_m = np.asarray(h5[s_path][()], dtype=float).ravel()
        power_w = np.asarray(h5[p_path][()], dtype=float)

    z_m, power_w = align_z_power(z_m, power_w)
    if power_w.shape[1] != s_m.size:
        raise ValueError(f"s length {s_m.size} != power shape {power_w.shape}")

    t_fs = s_m / c * 1.0e15
    order = np.argsort(t_fs)
    t_fs, power_w = t_fs[order], power_w[:, order]
    t_fs, keep = np.unique(t_fs, return_index=True)
    power_w = power_w[:, keep]

    energies, used_intervals = {}, {}
    for case in TIME_CASES:
        label = case["label"]
        energies[label], used_intervals[label] = integrate_intervals(
            power_w, t_fs, case["intervals_fs"]
        )
    return z_m, energies, used_intervals, (t_fs[0], t_fs[-1])


def find_shot_file(shot):
    shot_dir = os.path.join(BASE_DIR, f"shot_{shot}")
    paths = [
        os.path.join(shot_dir, "latter", "outputs", ROOTNAME),
        os.path.join(shot_dir, "latter", ROOTNAME),
        os.path.join(shot_dir, "outputs", ROOTNAME),
        os.path.join(shot_dir, ROOTNAME),
    ]
    files = [path for path in paths if os.path.isfile(path)]
    if not files:
        files = glob.glob(os.path.join(shot_dir, "**", ROOTNAME), recursive=True)
    return max(files, key=os.path.getmtime) if files else None


def choose_z_reference(z_list):
    lengths, counts = np.unique([len(z) for z in z_list], return_counts=True)
    common_length = lengths[np.argmax(counts)]
    candidates = [z for z in z_list if len(z) == common_length]
    return max(candidates, key=lambda z: z[-1])


def interpolate_z(z_m, values, z_ref_m):
    output = np.full(z_ref_m.shape, np.nan, dtype=float)
    mask = (z_ref_m >= z_m[0]) & (z_ref_m <= z_m[-1])
    output[mask] = np.interp(z_ref_m[mask], z_m, values)
    return output


def main():
    labels = [case["label"] for case in TIME_CASES]
    if len(labels) != len(set(labels)):
        raise ValueError("TIME_CASES labels must be unique")
    if PLOT_INDIVIDUAL_SHOTS and INDIVIDUAL_SHOT_CASE not in labels:
        raise ValueError(
            f"INDIVIDUAL_SHOT_CASE is not defined in TIME_CASES: "
            f"{INDIVIDUAL_SHOT_CASE!r}"
        )
    for case in TIME_CASES:
        case["intervals_fs"] = normalize_intervals(case["intervals_fs"])

    z_all = []
    energy_all = {label: [] for label in labels}
    used_shots = []
    first_used_intervals = None
    first_time_range = None

    for shot in range(SHOT_START, SHOT_END + 1):
        h5file = find_shot_file(shot)
        if h5file is None:
            print(f"[WARN] shot_{shot}: file not found")
            continue
        try:
            z_m, energies, used_intervals, time_range = load_shot(h5file)
        except Exception as exc:
            print(f"[WARN] shot_{shot}: {exc}")
            continue

        z_all.append(z_m)
        for label in labels:
            energy_all[label].append(energies[label])
        used_shots.append(shot)
        if first_used_intervals is None:
            first_used_intervals, first_time_range = used_intervals, time_range
        print(f"[OK] shot_{shot}: nz={len(z_m)}")

    if not used_shots:
        raise RuntimeError("No valid shots were loaded")

    z_ref = choose_z_reference(z_all)
    result = {}
    energy_stacks = {}
    for label in labels:
        stack = np.vstack([
            interpolate_z(z_m, energy_j, z_ref)
            for z_m, energy_j in zip(z_all, energy_all[label])
        ])
        energy_stacks[label] = stack
        mean_j = np.nanmean(stack, axis=0)
        std_j = np.nanstd(stack, axis=0, ddof=STD_DDOF)
        jitter = np.divide(
            100.0 * std_j, mean_j,
            out=np.full_like(mean_j, np.nan), where=mean_j > 0.0,
        )
        result[label] = (mean_j, jitter)

    stop = len(z_ref) - DROP_LAST_Z_POINTS
    if DROP_LAST_Z_POINTS < 0 or stop < 2:
        raise ValueError("Invalid DROP_LAST_Z_POINTS")
    z_plot = z_ref[:stop]

    fig, ax_energy = plt.subplots(figsize=FIGSIZE)
    ax_jitter = ax_energy.twinx()
    legend_handles = []

    if PLOT_INDIVIDUAL_SHOTS:
        individual_stack_mj = energy_stacks[INDIVIDUAL_SHOT_CASE][:, :stop] * 1.0e3
        for shot_energy_mj in individual_stack_mj:
            ax_energy.plot(
                z_plot, shot_energy_mj,
                color=INDIVIDUAL_SHOT_COLOR,
                alpha=INDIVIDUAL_SHOT_ALPHA,
                linewidth=INDIVIDUAL_SHOT_LINEWIDTH,
                zorder=1,
            )
        legend_handles.append(Line2D(
            [0], [0],
            color=INDIVIDUAL_SHOT_COLOR,
            alpha=0.75,
            linewidth=INDIVIDUAL_SHOT_LINEWIDTH,
            label=(
                f"Individual shots: {INDIVIDUAL_SHOT_CASE} "
                f"({len(used_shots)} shots)"
            ),
        ))

    for case in TIME_CASES:
        label, style = case["label"], case["linestyle"]
        mean_j, jitter = result[label]
        ax_energy.plot(
            z_plot, mean_j[:stop] * 1.0e3,
            color="tab:blue", linestyle=style, linewidth=2.4, zorder=3,
        )
        ax_jitter.plot(
            z_plot, jitter[:stop],
            color="tab:red", linestyle=style, linewidth=2.4, zorder=4,
        )
        legend_handles.append(Line2D(
            [0], [0], color="0.2", linestyle=style, linewidth=2.4,
            label=f"{label} [{interval_text(case['intervals_fs'])}]",
        ))

    ax_energy.set_xlabel("z (m)")
    ax_energy.set_ylabel("Pulse energy (mJ)", color="tab:blue")
    ax_energy.tick_params(axis="y", labelcolor="tab:blue")
    ax_energy.grid(True, alpha=0.35)
    if Z_LIM_M is not None:
        ax_energy.set_xlim(Z_LIM_M)
    if ENERGY_YLIM_MJ is not None:
        ax_energy.set_ylim(ENERGY_YLIM_MJ)

    ax_jitter.set_ylabel("RMS energy jitter (%)", color="tab:red")
    ax_jitter.tick_params(axis="y", labelcolor="tab:red")
    if JITTER_YLIM_PERCENT is not None:
        ax_jitter.set_ylim(JITTER_YLIM_PERCENT)

    ax_energy.legend(
        handles=legend_handles,
        title="Time integration cases",
        loc=LEGEND_LOC,
        bbox_to_anchor=LEGEND_BBOX_TO_ANCHOR,
        bbox_transform=ax_energy.transAxes,
        fontsize=LEGEND_FONT_SIZE,
        title_fontsize=LEGEND_TITLE_FONT_SIZE,
        framealpha=LEGEND_FRAME_ALPHA,
        borderaxespad=0.0,
    )
    fig.tight_layout()

    output_path = os.path.join(BASE_DIR, SAVE_NAME)
    fig.savefig(output_path, dpi=DPI)
    if SHOW_PLOT:
        plt.show()
    plt.close(fig)

    print("\n================ RESULT ================")
    print(f"Used shots      : {len(used_shots)}")
    if PLOT_INDIVIDUAL_SHOTS:
        print(f"Shot overlay    : {INDIVIDUAL_SHOT_CASE}")
    print(f"Data t range    : {first_time_range[0]:.6g}-{first_time_range[1]:.6g} fs")
    print(f"Last plotted z  : {z_plot[-1]:.6g} m")
    for case in TIME_CASES:
        label = case["label"]
        mean_j, jitter = result[label]
        print(f"\n{label}")
        print(f"  Requested t   : {interval_text(case['intervals_fs'])}")
        print(f"  Integrated t  : {interval_text(first_used_intervals[label])}")
        print(f"  Mean energy   : {mean_j[stop - 1] * 1.0e3:.6g} mJ")
        print(f"  RMS jitter    : {jitter[stop - 1]:.6g} %")
    print(f"\nSaved figure    : {output_path}")
    print("========================================")


if __name__ == "__main__":
    main()
