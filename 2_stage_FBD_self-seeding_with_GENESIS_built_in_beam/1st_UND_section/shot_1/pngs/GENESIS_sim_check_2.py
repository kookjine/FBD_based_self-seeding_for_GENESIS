import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import *

electron_mass_MeV  = m_e * c**2 / e * 1.e-6

hid = h5py.File('../built_in_10keV.out.h5','r')

# Plot bunch current and energy profiles at the beginning
s = hid['Global']['s'][()]/c*1e15                     # s   * 1e+15 => fs
current = hid['Beam']['current'][()][-1,:]*1e-3          # A   * 1e+3  => kA
beam_energy = hid['Beam']['energy'][()][-1,:]*electron_mass_MeV*1.e-3 # MeV * 1e+3  => GeV
bunching = np.nanmean(hid['Beam']['bunching'][()], axis=1)

fig,ax1 = plt.subplots()
color = 'tab:red'
ax1.set_xlabel(r'$s$ (fs)')
ax1.set_ylabel(r'$I$ (kA)',color = color)
ax1.tick_params(axis='y', labelcolor=color)
ax1.plot(s,current,color = color)

ax2 = ax1.twinx()
color = 'tab:blue'
ax2.set_ylabel(r'$E$ (GeV)',color = color)
ax2.tick_params(axis='y', labelcolor=color)
plt.ylim([6.125,6.145])
ax2.plot(s,beam_energy,color = color)
plt.savefig('current_and_energy_profiles.png')

# Plot the beam size profiles at the beginning
bx = hid['Beam']['xsize'][()][0,:]
by = hid['Beam']['ysize'][()][0,:]

fig,ax1 = plt.subplots()
plt.plot(s,bx*1e6,label=r'Beam: $\sigma_x$')
plt.plot(s,by*1e6,label=r'Beam: $\sigma_y$')
plt.legend()
ax1.set_xlabel(r'$s$ (fs)')
plt.ylabel(r'$\sigma_{x,y}$ ($\mu$m)')
plt.savefig('beam_size_profiles.png')

# Plot FEL energy and farfield power in z
z    = hid['Lattice']['zplot'][()]
energy = hid['Field']['Global']['energy'][()]*1e6 # FEL pulse energy in uJ
farfield = hid['Field']['Global']['intensity-farfield'][()]*1e-21

fig,ax1 = plt.subplots()
color = 'tab:red'
ax1.set_xlabel(r'$z$ (m)')
ax1.set_ylabel(r'$E$ ($\mu$J)',color = color)
ax1.tick_params(axis='y', labelcolor=color)
#ax1.semilogy(z,energy,color = color)
plt.plot(z,energy,color=color)
ax1.axvline(x=50, color='gray', linestyle='--', linewidth=1)
ax1.set_ylim([0.,None])
plt.savefig('energy.png')

fig,ax1 = plt.subplots()
color = 'tab:red'
ax1.set_xlabel(r'$z$ (m)')
ax1.set_ylabel(r'$b$',color = color)
ax1.tick_params(axis='y', labelcolor=color)
plt.plot(z,bunching,color=color)
ax1.axvline(x=50, color='gray', linestyle='--', linewidth=1)
ax1.set_ylim([0.,None])
plt.savefig('bunching.png')

# Generate waterfall power image
fig,ax1 = plt.subplots()
power =  hid['Field']['power'][()]
pmean= np.mean(power, axis = 1)
zmean =np.mean(power, axis=1)
for i in range(len(pmean)):
    if pmean[i] == 0:
        pmean[i]=1.
    power[i,:]*=1./pmean[i]
plt.imshow(np.flipud(power), aspect='auto', interpolation='none', extent=(np.min(s),np.max(s),np.min(z),np.max(z)))
plt.xlabel(r'$t$ (fs)')
plt.ylabel(r'$z$ (m)')
plt.savefig('power_waterfall.png')

hid.close()
exit()
