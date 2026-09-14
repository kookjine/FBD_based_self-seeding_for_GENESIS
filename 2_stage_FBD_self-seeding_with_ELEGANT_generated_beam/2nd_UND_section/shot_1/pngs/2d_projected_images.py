import h5py
from memory_profiler import memory_usage
import numpy as np
from scipy.constants import *
from datetime import datetime
import matplotlib.pyplot as plt

print(f"[START] Program begins at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# Memory check
mem_now = memory_usage()[0] / 1024
print(f"Used: {mem_now:.3f} GB")

# Open FEL field data file
file_path = '../outputs/Ref_5.0keV.177.fld.h5'
hid = h5py.File(file_path, 'r')

print(f"[INFO] Data file loaded at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
# Memory check
mem_now = memory_usage()[0] / 1024
print(f"Used: {mem_now:.3f} GB")

# Extract slice parameters
numb_slices = hid['slicecount'][()][0]
numb_pixels = len( hid['slice000001']['field-real'][()] ) # number of pixels per slice
nx          = int( np.sqrt(numb_pixels) )
ny          = int( np.sqrt(numb_pixels) )
cent_ind    = int( np.round( nx/2. ) )

# Generate data array
data = np.zeros( [ numb_slices, numb_pixels ], dtype=np.complex128 )
for i in np.arange( 1, numb_slices+1 ):
    slice_name = f'slice{i:06d}'
    data[i-1,:] = hid[slice_name]['field-real'][()] + 1j * hid[slice_name]['field-imag'][()]

print(f"[INFO] Data array generated at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
# Memory check
mem_now = memory_usage()[0] / 1024
print(f"Used: {mem_now:.3f} GB")

# Original data viz for checking
data_3d = np.abs(data.reshape(numb_slices,nx,ny).T)
data_xy = np.sum( data_3d, axis=2 )
data_xz = np.sum( data_3d, axis=1 )
data_z  = np.sum( data_xz, axis=0 )
data_c  = data_3d[ cent_ind, cent_ind ]

print(f"[INFO] Viz data generated at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
# Memory check
mem_now = memory_usage()[0] / 1024
print(f"Used: {mem_now:.3f} GB")

plt.figure(figsize=(8, 6))
plt.imshow( data_xy, cmap='inferno', origin='lower', aspect='auto' )
plt.colorbar()
plt.title('SASE field projected on xy plane')
plt.xlabel('x pixel')
plt.ylabel('y pixel')
plt.tight_layout()
plt.savefig("SASE_field_projected_on_xy.png", dpi=300, bbox_inches='tight')
#plt.show()

fig, ax1 = plt.subplots(figsize=(12, 4))
im = ax1.imshow(data_xz, cmap='inferno', origin='lower', aspect='auto')
ax1.set_xlabel('Number of slices')
ax1.set_ylabel('x(y) pixel')
ax1.set_title('SASE field projected on xz plane')
cbar = fig.colorbar(im, ax=ax1)
cbar.set_label('Intensity')
ax2 = ax1.twinx()
ax2.plot(data_z, color='white', linewidth=1.5, label='Total projection')
ax2.plot(data_c/np.max(data_c)*np.max(data_z), color='blue', linewidth=1.5, label='Normalized central values')
ax2.set_ylabel('Temporal intensity', color='black')
ax2.tick_params(axis='y', labelcolor='black')
ax2.set_ylim(0, 4.*np.max(data_z))
ax2.legend(loc='upper right')
fig.tight_layout()
plt.savefig("SASE_field_projected_on_xz_with_1D.png", dpi=300, bbox_inches='tight')


hid.close()
