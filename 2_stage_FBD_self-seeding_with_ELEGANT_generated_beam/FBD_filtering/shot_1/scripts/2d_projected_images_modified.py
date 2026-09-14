import h5py
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from scipy.constants import c as LIGHT_SPEED

try:
    from memory_profiler import memory_usage
except ImportError:
    memory_usage = None


# =========================
# User parameters
# =========================
FILE_PATH = '../genesis_fbd_filtered.fld.h5'
OUTPUT_XY_PATH = 'Field_projected_on_xy.png'
OUTPUT_XZ_PATH = 'Field_projected_on_xz_with_1D.png'

# Set these overrides only if the HDF5 metadata is missing or incorrect.
SLICE_SPACING_M_OVERRIDE = None     # Example: 1.0e-9
REF_POSITION_M_OVERRIDE = None      # Example: 0.0
GRID_SPACING_M_OVERRIDE = None      # Example: 1.0e-6

# If True, the first time sample is shifted to t = 0 fs.
SHIFT_TIME_TO_ZERO = False

# Display settings
CMAP = 'inferno'
VMAX_FRACTION_XZ = 0.0002
VMAX_FRACTION_XY = None
FIGSIZE_XY = (8, 6)
FIGSIZE_XZ = (12, 4)
DPI = 300


# =========================
# Helper functions
# =========================
def now_string():
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def print_memory_usage():
    if memory_usage is None:
        print('[INFO] memory_profiler is not available.')
        return
    mem_now = memory_usage()[0] / 1024
    print(f'Used: {mem_now:.3f} GB')


def read_scalar(dataset):
    value = dataset[()]
    if np.isscalar(value):
        return value.item()
    array = np.asarray(value).ravel()
    if array.size == 0:
        raise ValueError('Empty scalar dataset was found.')
    return array[0].item()


def read_root_scalar(hid, name, default=None):
    if name not in hid:
        if default is None:
            raise KeyError(f'Missing required root dataset: {name}')
        return default
    return read_scalar(hid[name])


def make_axis_edges(axis):
    axis = np.asarray(axis, dtype=float)
    if axis.size == 0:
        raise ValueError('Cannot make edges for an empty axis.')
    if axis.size == 1:
        half_width = 0.5
        return np.array([axis[0] - half_width, axis[0] + half_width])

    centers = 0.5 * (axis[:-1] + axis[1:])
    first_edge = axis[0] - 0.5 * (axis[1] - axis[0])
    last_edge = axis[-1] + 0.5 * (axis[-1] - axis[-2])
    return np.concatenate(([first_edge], centers, [last_edge]))


def get_time_axis_fs(hid, numb_slices):
    slice_spacing_m = (
        SLICE_SPACING_M_OVERRIDE
        if SLICE_SPACING_M_OVERRIDE is not None
        else read_root_scalar(hid, 'slicespacing')
    )
    ref_position_m = (
        REF_POSITION_M_OVERRIDE
        if REF_POSITION_M_OVERRIDE is not None
        else read_root_scalar(hid, 'refposition', 0.0)
    )

    s_axis_m = ref_position_m + np.arange(numb_slices, dtype=float) * slice_spacing_m
    time_axis_fs = s_axis_m / LIGHT_SPEED * 1.0e15

    if SHIFT_TIME_TO_ZERO:
        time_axis_fs = time_axis_fs - time_axis_fs[0]

    return time_axis_fs


def get_spatial_axis_um(hid, ngrid):
    grid_spacing_m = (
        GRID_SPACING_M_OVERRIDE
        if GRID_SPACING_M_OVERRIDE is not None
        else read_root_scalar(hid, 'gridsize')
    )
    index_axis = np.arange(ngrid, dtype=float) - 0.5 * (ngrid - 1)
    return index_axis * grid_spacing_m * 1.0e6


def load_field_data(hid, numb_slices, numb_pixels):
    data = np.zeros((numb_slices, numb_pixels), dtype=np.complex128)

    for i in range(1, numb_slices + 1):
        slice_name = f'slice{i:06d}'
        real_part = hid[slice_name]['field-real'][()]
        imag_part = hid[slice_name]['field-imag'][()]
        data[i - 1, :] = real_part + 1j * imag_part

    return data


def get_vmax(data, fraction):
    if fraction is None:
        return None
    data_max = np.max(data)
    if not np.isfinite(data_max) or data_max <= 0.0:
        return None
    return fraction * data_max


# =========================
# Main calculation
# =========================
print(f'[START] Program begins at {now_string()}')
print_memory_usage()

with h5py.File(FILE_PATH, 'r') as hid:
    print(f'[INFO] Data file loaded at {now_string()}')
    print_memory_usage()

    numb_slices = int(read_root_scalar(hid, 'slicecount'))
    numb_pixels = int(hid['slice000001']['field-real'][()].size)

    if 'gridpoints' in hid:
        nx = int(read_root_scalar(hid, 'gridpoints'))
    else:
        nx = int(round(np.sqrt(numb_pixels)))
    ny = nx

    if nx * ny != numb_pixels:
        raise ValueError(
            f'Cannot reshape field data: gridpoints={nx}, pixels={numb_pixels}'
        )

    time_axis_fs = get_time_axis_fs(hid, numb_slices)
    x_axis_um = get_spatial_axis_um(hid, nx)
    y_axis_um = get_spatial_axis_um(hid, ny)

    data = load_field_data(hid, numb_slices, numb_pixels)

print(f'[INFO] Data array generated at {now_string()}')
print_memory_usage()

# Field data layout is [slice, y, x].
field_3d = data.reshape(numb_slices, ny, nx)
intensity_3d = np.abs(field_3d) ** 2

# Projection on xy plane: y versus x, summed over slices.
data_xy = np.sum(intensity_3d, axis=0)

# Projection on xz plane: x versus time, summed over y.
data_xz = np.sum(intensity_3d, axis=1).T

# Total projection over x and y. The field dump is scaled so this is power in W.
power_mw = np.sum(data_xz, axis=0) * 1.0e-6

print(f'[INFO] Viz data generated at {now_string()}')
print_memory_usage()

# =========================
# xy projection plot
# =========================
x_edges_um = make_axis_edges(x_axis_um)
y_edges_um = make_axis_edges(y_axis_um)
xy_extent = [x_edges_um[0], x_edges_um[-1], y_edges_um[0], y_edges_um[-1]]

plt.figure(figsize=FIGSIZE_XY)
plt.imshow(
    data_xy,
    cmap=CMAP,
    origin='lower',
    aspect='auto',
    extent=xy_extent,
    vmax=get_vmax(data_xy, VMAX_FRACTION_XY),
)
plt.colorbar(label='Projected power contribution')
plt.title('Field projected on xy plane')
plt.xlabel(r'$x$ ($\mu$m)')
plt.ylabel(r'$y$ ($\mu$m)')
plt.tight_layout()
plt.savefig(OUTPUT_XY_PATH, dpi=DPI, bbox_inches='tight')
plt.close()

# =========================
# xz projection plot with 1D power trace
# =========================
time_edges_fs = make_axis_edges(time_axis_fs)
x_edges_um = make_axis_edges(x_axis_um)
xz_extent = [time_edges_fs[0], time_edges_fs[-1], x_edges_um[0], x_edges_um[-1]]

fig, ax1 = plt.subplots(figsize=FIGSIZE_XZ)
im = ax1.imshow(
    data_xz,
    cmap=CMAP,
    origin='lower',
    aspect='auto',
    extent=xz_extent,
    vmax=get_vmax(data_xz, VMAX_FRACTION_XZ),
)
ax1.set_xlabel(r'$t$ (fs)')
ax1.set_ylabel(r'$x$ ($\mu$m)')
ax1.set_title('Field projected on xz plane')
cbar = fig.colorbar(im, ax=ax1)
cbar.set_label('Projected power contribution')

ax2 = ax1.twinx()
ax2.plot(time_axis_fs, power_mw, color='white', linewidth=1.5, label='Total projection')
ax2.set_ylabel(r'$P$ (MW)', color='black')
ax2.tick_params(axis='y', labelcolor='black')

power_max = np.max(power_mw)
if np.isfinite(power_max) and power_max > 0.0:
    ax2.set_ylim(0.0, 0.0002 * power_max)
else:
    ax2.set_ylim(0.0, 1.0)

ax2.legend(loc='upper right')
fig.tight_layout()
plt.savefig(OUTPUT_XZ_PATH, dpi=DPI, bbox_inches='tight')
plt.close(fig)

print(f'[END] Program finished at {now_string()}')
