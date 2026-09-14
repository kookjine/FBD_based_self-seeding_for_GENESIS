import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import *

electron_mass_MeV  = m_e * c**2 / e * 1.e-6

hid = h5py.File('../outputs/Ref_10.0keV.out.h5','r')

# Plot bunch current and energy profiles at the beginning
s = hid['Global']['s'][()]/c*1e15                     # s   * 1e+15 => fs
z    = hid['Lattice']['zplot'][()]
current = hid['Beam']['current'][()][0,:]*1e-3          # A   * 1e+3  => kA
beam_energy = hid['Beam']['energy'][()][0,:]*electron_mass_MeV*1.e-3 # MeV * 1e+3  => GeV
bunching = np.nanmean(hid['Beam']['bunching'][()], axis=1)

# ... (your existing code) ...

# Generate waterfall bunching image
fig, ax1 = plt.subplots()

# 1. Retrieve the raw 2D bunching data (without averaging)
bunching_2d = hid['Beam']['bunching'][()]

# 2. Plot using imshow
# Unlike power, bunching is an absolute value (0 to 1), 
# so row-wise normalization is usually not necessary and can amplify noise at low z.
# vmin=0 and vmax=1 ensures the color scale represents the absolute bunching level.
im = plt.imshow(np.flipud(bunching_2d), aspect='auto', interpolation='none', 
           extent=(np.min(s), np.max(s), np.min(z), np.max(z)), 
           cmap='jet', vmin=0, vmax=1.0) 

plt.colorbar(im, label='Bunching Factor')
plt.xlabel(r'$t$ (fs)')
plt.ylabel(r'$z$ (m)')
plt.title('Bunching Waterfall') 
plt.savefig('bunching_waterfall.png')

hid.close()
exit()

