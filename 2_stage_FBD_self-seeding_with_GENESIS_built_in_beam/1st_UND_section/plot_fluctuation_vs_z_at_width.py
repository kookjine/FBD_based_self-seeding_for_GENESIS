import os
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# User settings
# ============================================================
base_dir = "/home4/pal/kmoon/GENESIS/built_in_tests/scanning_duration/5keV/0.26fs_Ib_5kA_emitx_0.3um"

TARGET_WIDTH_eV = 0.2

XLIM = (0.0, 50.0)
YLIM = (0.0, 1.0)

USE_DROP_LAST_TWO = True
DRAW_CHICANE_REGION = True

OUTPUT_NAME = "deltaW_over_deltaE_vs_z_width_nearest_valid.png"


def choose_nearest_valid_width(fluct_map, widths, target):
    valid_cols = []

    for iw in range(len(widths)):
        y = fluct_map[:, iw]
        n_valid = np.sum(np.isfinite(y))
        if n_valid > 0:
            valid_cols.append(iw)

    if len(valid_cols) == 0:
        raise RuntimeError("No finite column found in fluct_map.")

    valid_cols = np.array(valid_cols)
    iw_best = valid_cols[np.argmin(np.abs(widths[valid_cols] - target))]

    return int(iw_best)


def main():
    fluct_map = np.load(os.path.join(base_dir, "deltaW_over_deltaE_waterfall.npy"))
    widths = np.load(os.path.join(base_dir, "filtering_widths_eV.npy"))
    z_axis = np.load(os.path.join(base_dir, "z_axis_m.npy"))

    iw = choose_nearest_valid_width(fluct_map, widths, TARGET_WIDTH_eV)
    width_used = widths[iw]
    y = fluct_map[:, iw]

    if USE_DROP_LAST_TWO:
        z_plot = z_axis[:-2]
        y_plot = y[:-2]
        z_chicane = float(z_axis[-2])
    else:
        z_plot = z_axis
        y_plot = y
        z_chicane = float(z_axis[-1])

    print(f"Target filtering width      = {TARGET_WIDTH_eV:.6f} eV")
    print(f"Nearest valid grid width    = {width_used:.6f} eV")
    print(f"Width index                 = {iw}")
    print(f"Valid points after trimming = {np.sum(np.isfinite(y_plot))} / {len(y_plot)}")

    fig, ax = plt.subplots(figsize=(5, 4))

    ax.plot(
        z_plot,
        y_plot,
        color="tab:blue",
        lw=2,
        label=rf"$\Delta E$ = {width_used:.3f} eV",
    )

    ax.set_xlabel("z (m)")
    ax.set_ylabel(r"$\Delta W/\Delta E$ std / mean")
    ax.set_xlim(*XLIM)

    if YLIM is not None:
        ax.set_ylim(*YLIM)

    ax.grid(True)

    if DRAW_CHICANE_REGION:
        xmax = ax.get_xlim()[1]
        ax.axvspan(
            z_chicane,
            xmax,
            color="0.8",
            alpha=0.5,
            label="SS chicane",
            zorder=0,
        )

    ax.legend(loc="upper right")
    plt.tight_layout()

    out_png = os.path.join(base_dir, OUTPUT_NAME)
    plt.savefig(out_png, dpi=300)
    plt.close(fig)

    print(f"Saved: {out_png}")


if __name__ == "__main__":
    main()
