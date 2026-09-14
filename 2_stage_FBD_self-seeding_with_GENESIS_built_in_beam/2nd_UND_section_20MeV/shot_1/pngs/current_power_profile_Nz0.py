import os

import h5py
import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# User settings
# ============================================================
H5_PATH = "../built_in_10keV.out.h5"
NZ_INDEX = 0

# Axis limits. Use None for automatic scaling.
# Each side can also be None, for example: (0.0, None).
T_LIM_FS = None          # Example: (35.0, 72.0)
I_LIM_KA = (0.0, 6.0)          # Example: (0.0, 4.0)
P_LIM_MW = (0.0, 20.0)          # Example: (0.0, 250.0)

SAVE_PATH = "current_power_profile_Nz0.png"
FIGSIZE = (7.2, 5.2)
DPI = 300
SHOW_PLOT = False
GRID = True
# ============================================================

C_LIGHT_M_PER_S = 299792458.0
FS_PER_S = 1.0e15


def get_dataset(h5_file, path):
    """Read a required HDF5 dataset and return it as a NumPy array."""
    if path not in h5_file:
        raise KeyError(f"Required dataset not found: {path}")
    return np.asarray(h5_file[path][()])


def resolve_index(index, size, name):
    """Convert a possibly negative index to a valid non-negative index."""
    resolved = index if index >= 0 else size + index
    if resolved < 0 or resolved >= size:
        raise IndexError(
            f"{name}={index} is outside the available range "
            f"[-{size}, {size - 1}]"
        )
    return resolved


def select_nz_profile(data, nz_index, name):
    """Select one longitudinal profile from a 1D or 2D GENESIS dataset."""
    array = np.asarray(data, dtype=float).squeeze()

    if array.ndim == 1:
        if nz_index not in (0, -1):
            raise IndexError(
                f"{name} is one-dimensional, so only NZ_INDEX=0 or -1 is valid"
            )
        return array, 0

    if array.ndim != 2:
        raise ValueError(
            f"Unexpected shape for {name}: {array.shape}. "
            "Expected a 1D or 2D array."
        )

    resolved = resolve_index(nz_index, array.shape[0], "NZ_INDEX")
    return array[resolved, :], resolved


def apply_limits(ax, xlim=None, ylim=None):
    """Apply optional x and y limits, including one-sided limits."""
    if xlim is not None:
        if len(xlim) != 2:
            raise ValueError("T_LIM_FS must contain exactly two values")
        ax.set_xlim(left=xlim[0], right=xlim[1])

    if ylim is not None:
        if len(ylim) != 2:
            raise ValueError("A y-axis limit must contain exactly two values")
        ax.set_ylim(bottom=ylim[0], top=ylim[1])


def load_profiles(h5_path, nz_index):
    """Load time, beam current, and radiation power profiles."""
    with h5py.File(h5_path, "r") as h5_file:
        s_m = get_dataset(h5_file, "Global/s").astype(float).squeeze()
        current_all = get_dataset(h5_file, "Beam/current")
        power_all = get_dataset(h5_file, "Field/power")

        current_a, current_index = select_nz_profile(
            current_all,
            nz_index,
            "Beam/current",
        )
        power_w, power_index = select_nz_profile(
            power_all,
            nz_index,
            "Field/power",
        )

        if current_index != power_index:
            raise ValueError(
                "Beam/current and Field/power resolved to different Nz indices: "
                f"{current_index} and {power_index}"
            )

        z_m = None
        if "Lattice/zplot" in h5_file:
            zplot_m = np.asarray(h5_file["Lattice/zplot"][()]).squeeze()
            if zplot_m.ndim == 1 and current_index < zplot_m.size:
                z_m = float(zplot_m[current_index])

    if s_m.ndim != 1:
        raise ValueError(f"Unexpected shape for Global/s: {s_m.shape}")

    if len(s_m) != len(current_a):
        raise ValueError(
            "Global/s and Beam/current profile lengths do not match: "
            f"{len(s_m)} and {len(current_a)}"
        )

    if len(s_m) != len(power_w):
        raise ValueError(
            "Global/s and Field/power profile lengths do not match: "
            f"{len(s_m)} and {len(power_w)}"
        )

    t_fs = s_m / C_LIGHT_M_PER_S * FS_PER_S
    current_ka = current_a * 1.0e-3
    power_mw = power_w * 1.0e-6

    return t_fs, current_ka, power_mw, current_index, z_m


def make_plot(t_fs, current_ka, power_mw, nz_index, z_m):
    """Plot beam current and radiation power on two y axes."""
    fig, ax_current = plt.subplots(figsize=FIGSIZE)

    current_line = ax_current.plot(
        t_fs,
        current_ka,
        color="tab:red",
        linewidth=2.0,
        label=r"Current $I$",
    )[0]
    ax_current.set_xlabel(r"$t$ (fs)")
    ax_current.set_ylabel(r"$I$ (kA)", color="tab:red")
    ax_current.tick_params(axis="y", labelcolor="tab:red")
    apply_limits(ax_current, xlim=T_LIM_FS, ylim=I_LIM_KA)

    ax_power = ax_current.twinx()
    power_line = ax_power.plot(
        t_fs,
        power_mw,
        color="tab:blue",
        linewidth=2.0,
        label=r"Power $P$",
    )[0]
    ax_power.set_ylabel(r"$P$ (MW)", color="tab:blue")
    ax_power.tick_params(axis="y", labelcolor="tab:blue")
    apply_limits(ax_power, ylim=P_LIM_MW)

    if GRID:
        ax_current.grid(True, alpha=0.3)

    title = f"Current and power profiles at Nz = {nz_index}"
    if z_m is not None:
        title += f"  (z = {z_m:.4f} m)"
    ax_current.set_title(title)

    ax_current.legend(
        [current_line, power_line],
        [current_line.get_label(), power_line.get_label()],
        loc="best",
        framealpha=0.95,
    )

    fig.tight_layout()

    save_dir = os.path.dirname(os.path.abspath(SAVE_PATH))
    os.makedirs(save_dir, exist_ok=True)
    fig.savefig(SAVE_PATH, dpi=DPI, bbox_inches="tight")

    if SHOW_PLOT:
        plt.show()
    else:
        plt.close(fig)


def main():
    t_fs, current_ka, power_mw, nz_index, z_m = load_profiles(
        H5_PATH,
        NZ_INDEX,
    )
    make_plot(t_fs, current_ka, power_mw, nz_index, z_m)

    print("========================================")
    print(f"HDF5 file       : {H5_PATH}")
    print(f"Nz index        : {nz_index}")
    if z_m is not None:
        print(f"z position      : {z_m:.6f} m")
    print(f"Time range      : {np.nanmin(t_fs):.6f} to {np.nanmax(t_fs):.6f} fs")
    print(f"Peak current    : {np.nanmax(current_ka):.6f} kA")
    print(f"Peak power      : {np.nanmax(power_mw):.6f} MW")
    print(f"Saved figure    : {os.path.abspath(SAVE_PATH)}")
    print("========================================")


if __name__ == "__main__":
    main()
