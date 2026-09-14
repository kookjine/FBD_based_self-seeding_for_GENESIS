import h5py
import matplotlib.pyplot as plt
import numpy as np

hid = h5py.File('../../built_in_10keV.out.h5','r')

# time axis [fs]
t = hid['Global']['s'][()] / 3e8 * 1e15

# ---- fixed y-limits ----
P_ylim = (0, 5)            # MW
gamma_ylim = (16970, 17000) # <gamma>
sgamma_ylim = (0, 10)       # sigma_gamma 

for Nz in range(0, len(hid['Field']['Global']['energy']) - 1, 100):

    # Radiation power [MW]
    power = hid['Field']['power'][()][Nz, :] * 1e-9

    # Beam quantities 
    gamma = hid['Beam']['energy'][()][Nz, :]
    sigma_gamma = hid['Beam']['energyspread'][()][Nz, :]

    fig, ax1 = plt.subplots(figsize=(6.5, 4.5))

    # ---- Left axis: Power ----
    ax1.plot(t, power, color='tab:red', lw=1.8, label='Radiation power')
    ax1.set_xlabel(r'$t$ [fs]')
    ax1.set_ylabel(r'$P$ [GW]', color='tab:red')
    ax1.tick_params(axis='y', labelcolor='tab:red')
    ax1.set_ylim(*P_ylim)
    ax1.grid(True)

    # ---- Right axis 1: <gamma> ----
    ax2 = ax1.twinx()
    ax2.plot(t, gamma, color='tab:blue', lw=1.6, label=r'$\gamma$')
    ax2.set_ylabel(r'$\gamma$', color='tab:blue')
    ax2.tick_params(axis='y', labelcolor='tab:blue')
    ax2.set_ylim(*gamma_ylim)

    # ---- Right axis 2: sigma_gamma ----
    ax3 = ax1.twinx()
    ax3.spines['right'].set_position(('axes', 1.25))  
    ax3.plot(t, sigma_gamma, color='tab:green', lw=1.6, ls='--',
             label=r'$\Delta \gamma$')
    ax3.set_ylabel(r'$\Delta \gamma$', color='tab:green')
    ax3.tick_params(axis='y', labelcolor='tab:green')
    ax3.set_ylim(*sgamma_ylim)

    # ---- Legend ----
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    h3, l3 = ax3.get_legend_handles_labels()
    ax1.legend(h1 + h2 + h3, l1 + l2 + l3, loc='upper left')

    plt.tight_layout()
    plt.savefig(f'beam_power_gamma_{Nz}.png', dpi=300)
    plt.close()

hid.close()

