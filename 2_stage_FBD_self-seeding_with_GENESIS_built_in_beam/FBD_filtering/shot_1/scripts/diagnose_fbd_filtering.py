#!/usr/bin/env python3
import os
import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.constants import c, h, e
from scipy.fft import fft, fft2, fftfreq, fftshift


# ===============================
# BASIC IO
# ===============================
def read_field(fname):
    with h5py.File(fname, "r") as f:
        nslice = int(f["slicecount"][0])
        npix = len(f["slice000001"]["field-real"][()])
        nx = int(np.sqrt(npix))

        dx = float(f["gridsize"][0])
        wavelength = float(f["wavelength"][0])
        tspacing = float(f["slicespacing"][0]) / c

        field = np.zeros((nslice, npix), dtype=np.complex128)
        for i in range(nslice):
            grp = f[f"slice{i+1:06d}"]
            field[i] = grp["field-real"][()] + 1j * grp["field-imag"][()]

    return field, nx, dx, wavelength, tspacing


# ===============================
# SPECTRUM
# ===============================
def compute_spectrum(field, tspacing):
    Ef = fftshift(fft(field, axis=0, norm="ortho"), axes=0)
    freq = fftshift(fftfreq(field.shape[0], d=tspacing))
    spec = np.sum(np.abs(Ef) ** 2, axis=1)
    return freq, spec


# ===============================
# TIME WINDOW / MASK
# ===============================
def make_time_axis_fs(nslice, tspacing):
    return np.arange(nslice) * tspacing * 1e15


def mask_field_time_window(field, tspacing, tmin_fs, tmax_fs):
    """
    Keep only slices between tmin_fs and tmax_fs.
    Outside region is zeroed, so FFT grid/resolution stays identical.
    """
    nslice = field.shape[0]
    t_fs = make_time_axis_fs(nslice, tspacing)
    mask = (t_fs >= tmin_fs) & (t_fs <= tmax_fs)

    field_masked = np.zeros_like(field)
    field_masked[mask, :] = field[mask, :]
    return field_masked, t_fs, mask


# ===============================
# ANGULAR DISTRIBUTION
# ===============================
def compute_angular_maps(field, nx, dx, wavelength):
    cube = field.reshape(field.shape[0], nx, nx)

    # far-field angular intensity integrated over time slices
    Ek = fftshift(fft2(cube, axes=(1, 2), norm="ortho"), axes=(1, 2))
    Ik = np.sum(np.abs(Ek) ** 2, axis=0)

    fx = fftshift(fftfreq(nx, d=dx))
    fy = fftshift(fftfreq(nx, d=dx))
    kx = 2 * np.pi * fx
    ky = 2 * np.pi * fy

    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    k0 = 2 * np.pi / wavelength

    theta_x = KX / k0
    theta_y = KY / k0
    theta_r = np.sqrt(theta_x ** 2 + theta_y ** 2)

    return theta_x, theta_y, theta_r, Ik


def _positive_percentile_limits(arr, pmin=5.0, pmax=99.9):
    pos = arr[np.isfinite(arr) & (arr > 0)]
    if pos.size == 0:
        return 1e-12, 1.0

    vmax = float(np.percentile(pos, pmax))
    if vmax <= 0.0:
        vmax = float(np.max(pos))
    vmin = float(np.percentile(pos, pmin))
    vmin = max(vmin, vmax * 1e-8)
    return vmin, vmax


def plot_cartesian_angular_map(theta_x, theta_y, intensity, outpng, title, theta_plot_max_urad=15.0):
    tx = theta_x * 1e6
    ty = theta_y * 1e6

    vmin, vmax = _positive_percentile_limits(intensity, pmin=5.0, pmax=99.9)

    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    im = ax.pcolormesh(
        tx,
        ty,
        intensity.T + 1e-300,
        shading="auto",
        cmap="viridis",
        norm=LogNorm(vmin=vmin, vmax=vmax),
    )
    cb = plt.colorbar(im, ax=ax)
    cb.set_label("integrated angular intensity (arb., log scale)")

    ax.set_xlabel(r"$\theta_x$ ($\mu$rad)")
    ax.set_ylabel(r"$\theta_y$ ($\mu$rad)")
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.set_xlim(-theta_plot_max_urad, theta_plot_max_urad)
    ax.set_ylim(-theta_plot_max_urad, theta_plot_max_urad)

    plt.tight_layout()
    plt.savefig(outpng, dpi=200)
    plt.close(fig)



def plot_radial_histogram(theta_r_in, intensity_in, theta_r_out, intensity_out, outpng, theta_max_urad=None):
    rin = theta_r_in.ravel() * 1e6
    rout = theta_r_out.ravel() * 1e6

    if theta_max_urad is None:
        theta_max_urad = float(max(np.max(rin), np.max(rout)))

    bins = np.linspace(0.0, theta_max_urad, 200)

    plt.figure(figsize=(8, 4.6))
    plt.hist(rin, bins=bins, weights=intensity_in.ravel(), histtype="step", label="input", linewidth=1.5)
    plt.hist(rout, bins=bins, weights=intensity_out.ravel(), histtype="step", label="output", linewidth=1.5)
    plt.xlabel(r"$\theta_r$ ($\mu$rad)")
    plt.ylabel("weighted counts (arb.)")
    plt.yscale("log")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpng, dpi=200)
    plt.close()


# ===============================
# MAIN
# ===============================
INPUT = "/home4/pal/kmoon/GENESIS/built_in_tests/SS_5keV_220/1st_UND_section/shot_1/built_in_5keV.1561.fld.h5"
OUTPUT = "../genesis_fbd_filtered.fld.h5"
OUTDIR = "diagnostics_fbd"

# delayed FBD wake region in fs
DELAYED_WAKE_TMIN_FS = 0.0
DELAYED_WAKE_TMAX_FS = 100.0

# angular plotting windows
THETA_ZOOM_CORE_URAD = 15.0
THETA_WIDE_URAD = 60.0
RADIAL_HIST_MAX_URAD = 60.0


if __name__ == "__main__":
    os.makedirs(OUTDIR, exist_ok=True)

    f_in, nx, dx, wl, dt = read_field(INPUT)
    f_out, _, _, _, _ = read_field(OUTPUT)

    # ===== spectrum =====
    freq_in, spec_in = compute_spectrum(f_in, dt)
    freq_out, spec_out = compute_spectrum(f_out, dt)

    f_out_delayed, t_fs, delayed_mask = mask_field_time_window(
        f_out,
        dt,
        DELAYED_WAKE_TMIN_FS,
        DELAYED_WAKE_TMAX_FS,
    )
    freq_delayed, spec_delayed = compute_spectrum(f_out_delayed, dt)

    freq_in_eV = h * freq_in / e
    freq_out_eV = h * freq_out / e
    freq_delayed_eV = h * freq_delayed / e

    plt.figure(figsize=(8, 4))
    plt.plot(freq_in_eV, spec_in, label="input")
    plt.plot(freq_out_eV, spec_out, label="output")
    plt.plot(
        freq_delayed_eV,
        spec_delayed,
        label=f"output delayed FBD wake only ({DELAYED_WAKE_TMIN_FS:.1f} - {DELAYED_WAKE_TMAX_FS:.1f} fs)",
    )
    plt.xlabel("energy offset (eV)")
    plt.ylabel("integrated spectrum (arb.)")
    plt.xlim(-10, 10)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/spectrum_compare.png", dpi=200)
    plt.close()

    # ===== angular maps =====
    tx_in, ty_in, tr_in, I2d_in = compute_angular_maps(f_in, nx, dx, wl)
    tx_out, ty_out, tr_out, I2d_out = compute_angular_maps(f_out, nx, dx, wl)

    plot_cartesian_angular_map(
        tx_in,
        ty_in,
        I2d_in,
        f"{OUTDIR}/angular_cartesian_input_zoom.png",
        "Input far-field angular map (zoom)",
        theta_plot_max_urad=THETA_ZOOM_CORE_URAD,
    )
    plot_cartesian_angular_map(
        tx_out,
        ty_out,
        I2d_out,
        f"{OUTDIR}/angular_cartesian_output_zoom.png",
        "Filtered far-field angular map (zoom)",
        theta_plot_max_urad=THETA_ZOOM_CORE_URAD,
    )

    plot_cartesian_angular_map(
        tx_in,
        ty_in,
        I2d_in,
        f"{OUTDIR}/angular_cartesian_input_wide.png",
        "Input far-field angular map (wide)",
        theta_plot_max_urad=THETA_WIDE_URAD,
    )
    plot_cartesian_angular_map(
        tx_out,
        ty_out,
        I2d_out,
        f"{OUTDIR}/angular_cartesian_output_wide.png",
        "Filtered far-field angular map (wide)",
        theta_plot_max_urad=THETA_WIDE_URAD,
    )

    plot_radial_histogram(
        tr_in,
        I2d_in,
        tr_out,
        I2d_out,
        f"{OUTDIR}/angular_hist_compare.png",
        theta_max_urad=RADIAL_HIST_MAX_URAD,
    )

    print("Done.")
