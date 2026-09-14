from __future__ import annotations

import numpy as np

_LUT_CACHE: dict[
    tuple[str, int, int, int, float, float, float, float, int],
    tuple[np.ndarray, np.ndarray, np.ndarray],
] = {}


def normalize_lut_key(crystal_name, h, k, l, lambda_fel, d_crystal, fmin, fmax, n_coarse):
    return (
        str(crystal_name),
        int(h),
        int(k),
        int(l),
        float(lambda_fel),
        float(d_crystal),
        float(fmin),
        float(fmax),
        int(n_coarse),
    )


def get_a_lattice_from_setup_or_fallback(ds, crystal_name, h, k, l):
    h2 = float(h * h + k * k + l * l)
    root_hkl = np.sqrt(h2)

    dspacing_attr_candidates = [
        "dSpacing",
        "dSpacingSI",
        "dSpacingA",
        "d_spacing",
        "getDSpacing",
        "get_d_spacing",
    ]
    for name in dspacing_attr_candidates:
        if hasattr(ds, name):
            try:
                value = getattr(ds, name)()
                if value is None:
                    continue
                d_hkl = float(value)
                if d_hkl > 1e-6:
                    d_hkl *= 1e-10
                a_lattice = d_hkl * root_hkl
                return a_lattice, d_hkl
            except Exception:
                pass

    try:
        import xraylib

        crystal = xraylib.Crystal_GetCrystal(str(crystal_name))
        if crystal is not None:
            a_angstrom = crystal.get("a", None) if isinstance(crystal, dict) else None
            if a_angstrom is not None:
                a_lattice = float(a_angstrom) * 1e-10
                d_hkl = a_lattice / root_hkl
                return a_lattice, d_hkl
    except Exception:
        pass

    fallback_a = {
        "diamond": 3.567e-10,
        "si": 5.431e-10,
        "ge": 5.658e-10,
    }
    key = str(crystal_name).strip().lower()
    if key in fallback_a:
        a_lattice = fallback_a[key]
        d_hkl = a_lattice / root_hkl
        return a_lattice, d_hkl

    raise RuntimeError(
        f"Could not infer lattice constant for crystal_name={crystal_name!r}. "
        "Add the relevant d-spacing accessor to get_a_lattice_from_setup_or_fallback()."
    )


def infer_bragg_angle(lambda_fel, crystal_name="Diamond", h=2, k=2, l=0):
    from crystalpy.diffraction.GeometryType import BraggTransmission
    from crystalpy.diffraction.DiffractionSetupXraylib import DiffractionSetupXraylib

    ds = DiffractionSetupXraylib(
        geometry_type=BraggTransmission(),
        crystal_name=str(crystal_name),
        thickness=1.0e-6,
        miller_h=int(h),
        miller_k=int(k),
        miller_l=int(l),
        asymmetry_angle=0.0,
        azimuthal_angle=0.0,
    )

    _, d_hkl = get_a_lattice_from_setup_or_fallback(ds, crystal_name, h, k, l)
    arg = float(lambda_fel) / (2.0 * d_hkl)
    if not (0.0 < arg <= 1.0):
        raise ValueError(
            f"Invalid Bragg condition: lambda/(2 d_hkl) = {arg:.6e} "
            f"for crystal={crystal_name}, hkl=({h}{k}{l}), lambda={lambda_fel:.6e} m"
        )
    return np.arcsin(arg)



def infer_darwin_width_sigma(
    lambda_fel,
    d_crystal,
    fmin,
    fmax,
    n_coarse,
    crystal_name="Diamond",
    h=2,
    k=2,
    l=0,
    comm=None,
    rank=0,
    verbose=True,
    extrapolate_zero=False,
):
    """
    Infer a default angular Gaussian sigma [rad] from the on-axis crystal LUT.

    Strategy:
      1) Build/reuse the on-axis transmission LUT T(f).
      2) Estimate the FWHM of the central attenuation feature in |T(f)|.
      3) Convert that spectral FWHM into an angular HWHM via the physical
         small-angle Bragg detuning relation
             |df| = f_B * theta^2 / (2 tan(theta_B)^2).
      4) Map the resulting angular HWHM to a Gaussian amplitude sigma using
             exp[-theta^2 / (2 sigma^2)] = 1/2
         at the inferred half-maximum angle.

    This is still a model choice, but it ties the default angular cutoff to the
    LUT-derived on-axis dynamical diffraction width instead of a fixed hardcoded
    number.
    """
    freq_lut, T_real_lut, T_imag_lut = get_internal_lut(
        lambda_fel=lambda_fel,
        d_crystal=d_crystal,
        fmin=fmin,
        fmax=fmax,
        n_coarse=n_coarse,
        crystal_name=crystal_name,
        h=h,
        k=k,
        l=l,
        comm=comm,
        rank=rank,
        verbose=verbose,
    )

    T_abs = np.abs(T_real_lut + 1j * T_imag_lut)
    attenuation = np.max(T_abs) - T_abs

    idx0 = int(np.argmin(np.abs(freq_lut)))
    peak_idx = idx0
    search_half_width = max(4, len(freq_lut) // 20)
    lo = max(0, idx0 - search_half_width)
    hi = min(len(freq_lut), idx0 + search_half_width + 1)
    local_peak = int(np.argmax(attenuation[lo:hi]))
    peak_idx = lo + local_peak

    peak_val = float(attenuation[peak_idx])
    if not np.isfinite(peak_val) or peak_val <= 0.0:
        raise RuntimeError(
            'Could not infer Darwin width from LUT: no attenuation feature was found.'
        )

    half_val = 0.5 * peak_val

    left = peak_idx
    while left > 0 and attenuation[left] >= half_val:
        left -= 1
    right = peak_idx
    while right < len(freq_lut) - 1 and attenuation[right] >= half_val:
        right += 1

    def _interp_cross(i0, i1):
        x0 = float(freq_lut[i0]); x1 = float(freq_lut[i1])
        y0 = float(attenuation[i0]); y1 = float(attenuation[i1])
        if y1 == y0:
            return 0.5 * (x0 + x1)
        return x0 + (half_val - y0) * (x1 - x0) / (y1 - y0)

    if left == peak_idx or right == peak_idx:
        raise RuntimeError(
            'Could not bracket the LUT attenuation feature to infer a Darwin width.'
        )

    f_left = _interp_cross(left, left + 1)
    f_right = _interp_cross(right - 1, right)
    df_fwhm = float(abs(f_right - f_left))
    if not np.isfinite(df_fwhm) or df_fwhm <= 0.0:
        raise RuntimeError('Inferred LUT spectral FWHM is not positive.')

    theta_B = infer_bragg_angle(lambda_fel, crystal_name=crystal_name, h=h, k=k, l=l)
    tan_theta_B = np.tan(theta_B)
    if np.isclose(tan_theta_B, 0.0):
        raise ValueError(
            f'tan(theta_B) is too small for Darwin-width inference. theta_B = {theta_B:.6e} rad'
        )

    fB = 299792458.0 / float(lambda_fel)
    theta_hwhm = np.sqrt(max(0.0, df_fwhm * tan_theta_B**2 / (2.0 * fB)))
    sigma = theta_hwhm / np.sqrt(2.0 * np.log(2.0))

    if not np.isfinite(sigma) or sigma <= 0.0:
        raise RuntimeError('Inferred Darwin-width sigma is not positive.')

    return sigma

def build_crystalpy_lut_local(lambda_fel, d_crystal, fmin, fmax, n_coarse, crystal_name="Diamond", h=2, k=2, l=0):
    from scipy.constants import c, hbar, e
    from crystalpy.diffraction.GeometryType import BraggTransmission
    from crystalpy.diffraction.DiffractionSetupXraylib import DiffractionSetupXraylib
    from crystalpy.diffraction.Diffraction import Diffraction
    from crystalpy.util.Vector import Vector
    from crystalpy.util.Photon import Photon

    freq = np.linspace(fmin, fmax, int(n_coarse), dtype=np.float64)
    k0 = 2.0 * np.pi / float(lambda_fel)

    ds = DiffractionSetupXraylib(
        geometry_type=BraggTransmission(),
        crystal_name=str(crystal_name),
        thickness=float(d_crystal),
        miller_h=int(h),
        miller_k=int(k),
        miller_l=int(l),
        asymmetry_angle=0.0,
        azimuthal_angle=0.0,
    )

    _, d_hkl = get_a_lattice_from_setup_or_fallback(ds, crystal_name, h, k, l)
    theta0 = np.arcsin(np.pi / (d_hkl * k0))
    omega0 = c * k0

    omega_abs = omega0 + 2.0 * np.pi * freq
    energy_ev = hbar * omega_abs / e

    diffraction = Diffraction()
    direction = Vector(0.0, np.cos(theta0), -np.abs(np.sin(theta0)))
    T = np.zeros_like(energy_ev, dtype=np.complex128)

    for i, Eev in enumerate(energy_ev):
        photon = Photon(energy_in_ev=float(Eev), direction_vector=direction)
        coeffs = diffraction.calculateDiffractedComplexAmplitudes(
            ds,
            photon,
            calculation_method=1,
        )
        if "T_sigma" in coeffs:
            T[i] = coeffs["T_sigma"]
        elif "S" in coeffs:
            T[i] = coeffs["S"]
        else:
            raise KeyError(f"Available keys: {list(coeffs.keys())}")

    return freq, T.real.copy(), T.imag.copy()


def get_internal_lut(lambda_fel, d_crystal, fmin, fmax, n_coarse, crystal_name="Diamond", h=2, k=2, l=0, comm=None, rank=0, verbose=True):
    key = normalize_lut_key(crystal_name, h, k, l, lambda_fel, d_crystal, fmin, fmax, n_coarse)

    if key in _LUT_CACHE:
        if verbose:
            print(f"[{rank}] Reusing cached internal LUT.")
        return _LUT_CACHE[key]

    if comm is None:
        if verbose:
            print(f"[{rank}] Building internal LUT locally (no MPI broadcast). crystal={crystal_name} ({h}{k}{l})")
        lut = build_crystalpy_lut_local(lambda_fel, d_crystal, fmin, fmax, n_coarse, crystal_name=crystal_name, h=h, k=k, l=l)
    else:
        comm_rank = comm.Get_rank()
        if comm_rank == 0:
            if verbose:
                print(f"[{rank}] Building internal LUT on rank 0 for broadcast. crystal={crystal_name} ({h}{k}{l})")
            lut = build_crystalpy_lut_local(lambda_fel, d_crystal, fmin, fmax, n_coarse, crystal_name=crystal_name, h=h, k=k, l=l)
        else:
            lut = None
        lut = comm.bcast(lut, root=0)
        if verbose:
            print(f"[{rank}] Received internal LUT via MPI broadcast.")

    freq, T_real, T_imag = lut
    if np.any(np.diff(freq) <= 0):
        idx = np.argsort(freq)
        freq = freq[idx]
        T_real = T_real[idx]
        T_imag = T_imag[idx]

    _LUT_CACHE[key] = (freq, T_real, T_imag)
    return _LUT_CACHE[key]


def crystalpy_transmission_from_internal_lut(
    frequency,
    lambda_fel,
    d_crystal,
    fmin,
    fmax,
    n_coarse,
    crystal_name="Diamond",
    h=2,
    k=2,
    l=0,
    extrapolate_zero=False,
    comm=None,
    rank=0,
    verbose=True,
):
    freq_lut, T_real_lut, T_imag_lut = get_internal_lut(
        lambda_fel=lambda_fel,
        d_crystal=d_crystal,
        fmin=fmin,
        fmax=fmax,
        n_coarse=n_coarse,
        crystal_name=crystal_name,
        h=h,
        k=k,
        l=l,
        comm=comm,
        rank=rank,
        verbose=verbose,
    )

    if extrapolate_zero:
        left_r = right_r = 0.0
        left_i = right_i = 0.0
    else:
        left_r = T_real_lut[0]
        right_r = T_real_lut[-1]
        left_i = T_imag_lut[0]
        right_i = T_imag_lut[-1]

    T_real = np.interp(frequency, freq_lut, T_real_lut, left=left_r, right=right_r)
    T_imag = np.interp(frequency, freq_lut, T_imag_lut, left=left_i, right=right_i)
    return T_real + 1j * T_imag
