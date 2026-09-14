from __future__ import annotations

from dataclasses import dataclass
import h5py
import numpy as np
from scipy.constants import c


@dataclass
class GenesisFieldMetadata:
    gridpoints: int
    gridsize: float
    refposition: float
    slicespacing: float
    wavelength: float
    version_info: dict
    nx: int
    ny: int
    tspacing: float
    dx: float
    dy: float
    numb_slices: int


REQUIRED_VERSION_KEYS = ["Major", "Minor", "Revision", "Beta", "Build_Info"]


def read_genesis_field(filename: str):
    with h5py.File(filename, "r") as hid:
        numb_slices = int(hid["slicecount"][()][0])
        numb_pixels = len(hid["slice000001"]["field-real"][()])
        nx = int(np.sqrt(numb_pixels))
        ny = nx

        tspacing = hid["slicespacing"][()][0] / c
        dx = float(hid["gridsize"][()][0])
        dy = dx

        data_full = np.zeros((numb_slices, nx * ny), dtype=np.complex128)
        for i in range(1, numb_slices + 1):
            slice_name = f"slice{i:06d}"
            real = hid[slice_name]["field-real"][()]
            imag = hid[slice_name]["field-imag"][()]
            data_full[i - 1, :] = real + 1j * imag

        version_info = {
            "Major": hid["Meta"]["Version"]["Major"][()][0],
            "Minor": hid["Meta"]["Version"]["Minor"][()][0],
            "Revision": hid["Meta"]["Version"]["Revision"][()][0],
            "Beta": hid["Meta"]["Version"]["Beta"][()][0],
            "Build_Info": hid["Meta"]["Version"]["Build_Info"][()][0],
        }

        metadata = GenesisFieldMetadata(
            gridpoints=int(hid["gridpoints"][()][0]),
            gridsize=float(hid["gridsize"][()][0]),
            refposition=float(hid["refposition"][()][0]),
            slicespacing=float(hid["slicespacing"][()][0]),
            wavelength=float(hid["wavelength"][()][0]),
            version_info=version_info,
            nx=nx,
            ny=ny,
            tspacing=tspacing,
            dx=dx,
            dy=dy,
            numb_slices=numb_slices,
        )

    return data_full, metadata


def save_genesis_field(
    filename,
    field_data,
    version_info=None,
    gridpoints=None,
    gridsize=None,
    refposition=None,
    slicespacing=None,
    wavelength=None,
    int_xy=None,
    int_xz=None,
    int_yz=None,
):
    nslice, numb_pixels = field_data.shape
    nx = int(np.sqrt(numb_pixels))
    ny = int(np.sqrt(numb_pixels))

    with h5py.File(filename, 'w') as f:
        f.create_dataset('slicecount', data=np.array([nslice], dtype=np.int32))

        if gridpoints is not None:
            f.create_dataset('gridpoints', data=np.array([gridpoints], dtype=np.int32))
        if gridsize is not None:
            f.create_dataset('gridsize', data=np.array([gridsize], dtype=np.float64))
        if refposition is not None:
            f.create_dataset('refposition', data=np.array([refposition], dtype=np.float64))
        if slicespacing is not None:
            f.create_dataset('slicespacing', data=np.array([slicespacing], dtype=np.float64))
        if wavelength is not None:
            f.create_dataset('wavelength', data=np.array([wavelength], dtype=np.float64))

        if int_xy is not None:
            int_xy = np.asarray(int_xy, dtype=np.float64)
            if int_xy.shape != (nx * ny,):
                raise ValueError(f"The shape of int_xy should be ({nx * ny},).")
            f.create_dataset('int_xy', data=int_xy)
        if int_xz is not None:
            int_xz = np.asarray(int_xz, dtype=np.float64)
            if int_xz.shape != (nx, nslice):
                raise ValueError(f"The shape of int_xz should be ({nx}, {nslice}).")
            f.create_dataset('int_xz', data=int_xz)
        if int_yz is not None:
            int_yz = np.asarray(int_yz, dtype=np.float64)
            if int_yz.shape != (ny, nslice):
                raise ValueError(f"The shape of int_yz should be ({ny}, {nslice}).")
            f.create_dataset('int_yz', data=int_yz)

        for i in range(nslice):
            group_name = f'slice{i+1:06d}'
            grp = f.create_group(group_name)
            grp.create_dataset('field-real', data=np.real(field_data[i]).astype(np.float64))
            grp.create_dataset('field-imag', data=np.imag(field_data[i]).astype(np.float64))

        if version_info is not None:
            meta_grp = f.create_group('Meta')
            ver_grp = meta_grp.create_group('Version')
            for key in REQUIRED_VERSION_KEYS:
                if key not in version_info:
                    raise ValueError(f"version_info is missing required key: {key}")
                val = version_info[key]
                if key == 'Build_Info':
                    ver_grp.create_dataset(key, data=np.bytes_(val))
                else:
                    ver_grp.create_dataset(key, data=np.array([val], dtype=np.float64))

    print(f"[+] GENESIS compatible field data saved: {filename}")



def load_genesis4_field(filename: str):
    """Load GENESIS field and return (field_3d, meta_dict).

    field_3d shape: (nslice, nx, ny)
    meta_dict keys include tspacing, wavelength, dx, dy and original metadata.
    """
    data_flat, metadata = read_genesis_field(filename)
    field_3d = data_flat.reshape(metadata.numb_slices, metadata.nx, metadata.ny)
    meta = {
        "gridpoints": metadata.gridpoints,
        "gridsize": metadata.gridsize,
        "refposition": metadata.refposition,
        "slicespacing": metadata.slicespacing,
        "wavelength": metadata.wavelength,
        "version_info": metadata.version_info,
        "nx": metadata.nx,
        "ny": metadata.ny,
        "tspacing": metadata.tspacing,
        "dx": metadata.dx,
        "dy": metadata.dy,
        "numb_slices": metadata.numb_slices,
    }
    return field_3d, meta



def save_filtered_field_h5(output_path: str, filtered_field, input_meta: dict):
    """Save filtered field using metadata from load_genesis4_field."""
    field = np.asarray(filtered_field)
    if field.ndim != 3:
        raise ValueError(f"filtered_field must have shape (nslice, nx, ny); got {field.shape}")
    nslice, nx, ny = field.shape
    if nx != ny:
        raise ValueError(f"Only square transverse grids are supported; got nx={nx}, ny={ny}")

    field_flat = field.reshape(nslice, nx * ny)
    save_genesis_field(
        filename=output_path,
        field_data=field_flat,
        version_info=input_meta.get("version_info"),
        gridpoints=input_meta.get("gridpoints", nx),
        gridsize=input_meta.get("gridsize", input_meta.get("dx")),
        refposition=input_meta.get("refposition"),
        slicespacing=input_meta.get("slicespacing", input_meta.get("tspacing", 0.0) * c),
        wavelength=input_meta.get("wavelength"),
    )
