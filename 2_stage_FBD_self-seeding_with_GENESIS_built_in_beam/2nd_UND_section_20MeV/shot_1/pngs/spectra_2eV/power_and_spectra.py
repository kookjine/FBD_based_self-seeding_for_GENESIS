import h5py
import matplotlib.pyplot as plt
import numpy as np

# ===================== User parameters =====================
H5_PATH = '../../built_in_10keV.out.h5'
NZ_STEP = 100
ZPAD_FACTOR = 8
E_PH_RANGE_KEV = (9.999, 10.001)

# Plot range controls. Use None for automatic scaling.
T_RANGE_FS = None                  # Example: (35.0, 72.0)
P_YLIM_MW = (0.0, 2.0)                   # Example: (0.0, 250.0)
I_YLIM_GW_PER_URAD2 = (0.0, 5.0)         # Example: (0.0, 600.0)
PHASE_YLIM_RAD = None              # Example: (-20.0, 20.0)
PHASE_SLOPE_YLIM_EV = None         # Example: (-5.0, 5.0)

PHASE_REL_THRESHOLD = 1.0e-3
MIN_PHASE_POINTS = 3
PLOT_PHASE_SLOPE = True
DPI = 300
# ===========================================================

C_LIGHT = 3.0e8
H_EVS = 4.135667696e-15
HBAR_EVS = 6.582119569e-16
FS_TO_S = 1.0e-15


def apply_limits(ax, xlim=None, ylim=None):
    """Apply axis limits if they are provided."""
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)


def unwrap_phase_segments(phase_rad, valid_mask, min_points=3):
    """Unwrap phase only inside contiguous valid regions."""
    phase_rad = np.asarray(phase_rad, dtype=float)
    valid_mask = np.asarray(valid_mask, dtype=bool)
    out = np.full_like(phase_rad, np.nan, dtype=float)

    if phase_rad.size == 0:
        return out

    idx = np.flatnonzero(valid_mask)
    if idx.size == 0:
        return out

    breaks = np.where(np.diff(idx) > 1)[0] + 1
    groups = np.split(idx, breaks)

    for group in groups:
        if group.size >= min_points:
            out[group] = np.unwrap(phase_rad[group])

    return out


def gradient_segments(x, y, valid_mask, min_points=3):
    """Calculate dy/dx inside contiguous valid regions."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid_mask = np.asarray(valid_mask, dtype=bool) & np.isfinite(y)
    out = np.full_like(y, np.nan, dtype=float)

    idx = np.flatnonzero(valid_mask)
    if idx.size == 0:
        return out

    breaks = np.where(np.diff(idx) > 1)[0] + 1
    groups = np.split(idx, breaks)

    for group in groups:
        if group.size >= min_points:
            out[group] = np.gradient(y[group], x[group])

    return out


def make_valid_phase_mask(weight, rel_threshold):
    """Select points where phase is meaningful."""
    weight = np.asarray(weight, dtype=float)
    max_weight = np.nanmax(weight) if weight.size else 0.0
    if not np.isfinite(max_weight) or max_weight <= 0.0:
        return np.zeros_like(weight, dtype=bool)
    return weight > rel_threshold * max_weight


with h5py.File(H5_PATH, 'r') as hid:
    s_m = hid['Global']['s'][()]              # [m]
    t_fs = s_m / C_LIGHT / FS_TO_S            # [fs]
    dt_s = np.mean(np.diff(s_m)) / C_LIGHT    # [s]

    energy_uJ_all = hid['Field']['Global']['energy'][()] * 1e6  # [uJ]
    freq_eV = hid['Global']['frequency'][()]                    # [eV]
    e0_eV = freq_eV[len(freq_eV) // 2]

    power_all = hid['Field']['power'][()]
    intensity_far_all = hid['Field']['intensity-farfield'][()]
    phase_far_all = hid['Field']['phase-farfield'][()]

    for nz in range(0, len(energy_uJ_all) - 1, NZ_STEP):
        power_MW = power_all[nz, :] * 1e-6
        farfield_plot = intensity_far_all[nz, :] * 1e-24 * 1e3
        phase_raw = phase_far_all[nz, :]
        sig = intensity_far_all[nz, :]
        energy_uJ = energy_uJ_all[nz]

        # === Power + farfield plot ===
        fig, ax1 = plt.subplots()
        color = 'tab:red'
        ax1.set_xlabel(r'$t$ (fs)')
        ax1.set_ylabel(r'$P$ (MW)', color=color)
        ax1.plot(t_fs, power_MW, color=color)
        ax1.tick_params(axis='y', labelcolor=color)
        apply_limits(ax1, xlim=T_RANGE_FS, ylim=P_YLIM_MW)

        ax2 = ax1.twinx()
        color = 'tab:blue'
        ax2.set_ylabel(r'$I(\theta=0)$ (GW/$\mu$rad$^2$)', color=color)
        ax2.plot(t_fs, farfield_plot, color=color)
        ax2.tick_params(axis='y', labelcolor=color)
        apply_limits(ax2, ylim=I_YLIM_GW_PER_URAD2)

        plt.tight_layout()
        plt.savefig(f'power_{nz}.png', dpi=DPI)
        plt.close()

        # === Farfield phase plot ===
        valid_phase = make_valid_phase_mask(sig, PHASE_REL_THRESHOLD)
        phase_unwrapped = unwrap_phase_segments(
            phase_raw,
            valid_phase,
            min_points=MIN_PHASE_POINTS,
        )

        fig, ax1 = plt.subplots()
        color = 'tab:blue'
        ax1.set_xlabel(r'$t$ (fs)')
        ax1.set_ylabel(r'$I(\theta=0)$ (GW/$\mu$rad$^2$)', color=color)
        ax1.plot(t_fs, farfield_plot, color=color, alpha=0.45)
        ax1.tick_params(axis='y', labelcolor=color)
        apply_limits(ax1, xlim=T_RANGE_FS, ylim=I_YLIM_GW_PER_URAD2)

        ax2 = ax1.twinx()
        color = 'tab:purple'
        ax2.set_ylabel(r'Unwrapped phase $\phi$ (rad)', color=color)
        ax2.plot(t_fs, phase_unwrapped, color=color)
        ax2.tick_params(axis='y', labelcolor=color)
        apply_limits(ax2, ylim=PHASE_YLIM_RAD)

        plt.tight_layout()
        plt.savefig(f'phase_farfield_{nz}.png', dpi=DPI)
        plt.close()

        # === Phase slope plot ===
        if PLOT_PHASE_SLOPE:
            dphi_dt_rad_per_fs = gradient_segments(
                t_fs,
                phase_unwrapped,
                valid_phase,
                min_points=MIN_PHASE_POINTS,
            )
            phase_energy_offset_eV = HBAR_EVS / FS_TO_S * dphi_dt_rad_per_fs

            fig, ax1 = plt.subplots()
            color = 'tab:blue'
            ax1.set_xlabel(r'$t$ (fs)')
            ax1.set_ylabel(r'$I(\theta=0)$ (GW/$\mu$rad$^2$)', color=color)
            ax1.plot(t_fs, farfield_plot, color=color, alpha=0.45)
            ax1.tick_params(axis='y', labelcolor=color)
            apply_limits(ax1, xlim=T_RANGE_FS, ylim=I_YLIM_GW_PER_URAD2)

            ax2 = ax1.twinx()
            color = 'tab:green'
            ax2.set_ylabel(r'$\hbar d\phi/dt$ (eV)', color=color)
            ax2.plot(t_fs, phase_energy_offset_eV, color=color)
            ax2.tick_params(axis='y', labelcolor=color)
            apply_limits(ax2, ylim=PHASE_SLOPE_YLIM_EV)

            plt.tight_layout()
            plt.savefig(f'phase_slope_farfield_{nz}.png', dpi=DPI)
            plt.close()

        # === Spectrum plot with zero padding ===
        signal = np.sqrt(np.maximum(sig, 0.0)) * np.exp(1j * phase_raw)

        n0 = signal.size
        nfft = int(ZPAD_FACTOR * n0)

        df = np.fft.fftshift(np.fft.fftfreq(nfft, d=dt_s))
        dE = H_EVS * df
        freq_pad = e0_eV + dE

        spec_raw = np.abs(np.fft.fftshift(np.fft.fft(signal, n=nfft))) ** 2

        dE_pad = np.mean(np.diff(freq_pad))
        norm = energy_uJ / np.sum(spec_raw * dE_pad)
        spec = norm * spec_raw

        fig, ax1 = plt.subplots()
        ax1.plot(freq_pad * 1e-3, spec)
        ax1.set_xlim(E_PH_RANGE_KEV)
        ax1.set_xlabel(r'$E_{ph}$ (keV)')
        ax1.set_ylabel(r'$P(E_{ph})$ ($\mu$J/eV)')
        plt.tight_layout()
        plt.savefig(f'farfield_spectrum_{nz}_zpad{ZPAD_FACTOR}.png', dpi=DPI)
        plt.close()
