import h5py
import matplotlib.pyplot as plt
import numpy as np

hid = h5py.File('../outputs/built_in_5keV.out.h5','r')

# plot the lattice

z = hid['Lattice']['z'][()]
aw = hid['Lattice']['aw'][()]
qf = hid['Lattice']['qf'][()]

fig,ax1 = plt.subplots()
color = 'tab:red'
ax1.set_xlabel(r'$z$ (m)')
ax1.set_ylabel(r'$a_w$',color = color)
ax1.tick_params(axis='y', labelcolor=color)
ax1.step(z,aw,color = color, where='post')

ax2 = ax1.twinx()
color = 'tab:blue'
ax2.set_ylabel(r'$k_1$ (m$^{-2}$)',color = color)
ax2.tick_params(axis='y', labelcolor=color)
ax2.step(z,qf,color = color,where='post')
plt.savefig('lattice.png')

fig,ax1 = plt.subplots()
# plot the beam sizes
z = hid['Lattice']['zplot'][()]
current = hid['Beam']['current'][()]
rep = 1.e-9
current[current==0] = rep
xs = hid['Beam']['xsize'][()]
xs = np.average( xs, axis=1, weights=current )
ys = hid['Beam']['ysize'][()]
ys = np.average( ys, axis=1, weights=current )

plt.plot(z,xs*1e6,label=r'Beam: $\sigma_x$')
plt.plot(z,ys*1e6,label=r'Beam: $\sigma_y$')
plt.legend()
plt.xlabel(r'$z$ (m)')
plt.ylabel(r'$\sigma_{x,y}$ ($\mu$m)')
plt.ylim([0,None])
plt.savefig('beam_sizes.png')

fig,ax1 = plt.subplots()
# plot the beam sizes
z = hid['Lattice']['zplot'][()]
current = hid['Beam']['current'][()]
rep = 1.e-9
current[current==0] = rep
xp = hid['Beam']['xposition'][()]
xp = np.average( xp, axis=1, weights=current )
yp = hid['Beam']['yposition'][()]
yp = np.average( yp, axis=1, weights=current )

plt.plot(z,xp*1e6,label=r'Beam: $\sigma_x$')
plt.plot(z,yp*1e6,label=r'Beam: $\sigma_y$')
plt.legend()
plt.xlabel(r'$z$ (m)')
plt.ylabel(r'$\sigma_{x,y}$ ($\mu$m)')
#plt.ylim([0,None])
plt.savefig('beam_positions.png')

#hid.close()
