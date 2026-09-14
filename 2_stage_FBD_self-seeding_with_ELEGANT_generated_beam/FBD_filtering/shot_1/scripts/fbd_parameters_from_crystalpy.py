import numpy as np
from scipy.constants import h, c, hbar, e


def _to_complex_scalar(value):
    if value is None:
        raise TypeError("Cannot convert None to complex.")

    if isinstance(value, complex):
        return value

    if np.isscalar(value):
        return complex(value)

    try:
        arr = np.asarray(value)
        if arr.size == 1:
            return complex(arr.reshape(-1)[0])
    except Exception:
        pass

    for re_name, im_name in [("real", "imag"), ("getReal", "getImag")]:
        if hasattr(value, re_name) and hasattr(value, im_name):
            re_obj = getattr(value, re_name)
            im_obj = getattr(value, im_name)
            re_val = re_obj() if callable(re_obj) else re_obj
            im_val = im_obj() if callable(im_obj) else im_obj
            return complex(re_val, im_val)

    if hasattr(value, "getComplexAmplitude"):
        return complex(value.getComplexAmplitude())

    raise TypeError(f"Could not convert object of type {type(value)!r} to complex.")


def _first_working_call(obj, method_names, args_list=None, kwargs_list=None):
    args_list = args_list or [()]
    kwargs_list = kwargs_list or [{}]
    errors = []

    for name in method_names:
        if not hasattr(obj, name):
            continue
        method = getattr(obj, name)
        if not callable(method):
            continue

        for args in args_list:
            for kwargs in kwargs_list:
                try:
                    return method(*args, **kwargs)
                except Exception as exc:
                    errors.append(f"{name}{args}{kwargs} -> {exc}")

    msg = "No supported crystalpy method call succeeded.\nTried:\n  - " + "\n  - ".join(errors[:20])
    raise RuntimeError(msg)


def _make_diffraction_setup(crystal_name, d_crystal_m, h, k, l, asymmetry_angle_rad=0.0):
    from crystalpy.diffraction.GeometryType import BraggTransmission
    from crystalpy.diffraction.DiffractionSetupXraylib import DiffractionSetupXraylib

    return DiffractionSetupXraylib(
        geometry_type=BraggTransmission(),
        crystal_name=str(crystal_name),
        thickness=float(d_crystal_m),
        miller_h=int(h),
        miller_k=int(k),
        miller_l=int(l),
        asymmetry_angle=float(asymmetry_angle_rad),
        azimuthal_angle=0.0,
    )


def _get_d_hkl_from_setup_or_fallback(setup, h, k, l, a_lattice_m=None):
    for method_name in ["dSpacing", "d_spacing", "getDSpacing", "dSpacingSI", "getDSpacingSI"]:
        if hasattr(setup, method_name):
            meth = getattr(setup, method_name)
            try:
                value = meth() if callable(meth) else meth
                value = float(np.asarray(value).reshape(-1)[0])
                if value > 0:
                    if value > 1e-6:
                        value *= 1e-10
                    return value
            except Exception:
                pass

    crystal_obj = None
    for name in ["crystal", "getCrystal"]:
        if hasattr(setup, name):
            try:
                maybe = getattr(setup, name)
                crystal_obj = maybe() if callable(maybe) else maybe
                break
            except Exception:
                pass

    if crystal_obj is not None:
        for method_name in ["dSpacing", "d_spacing", "getDSpacing", "dSpacingSI", "getDSpacingSI"]:
            if hasattr(crystal_obj, method_name):
                meth = getattr(crystal_obj, method_name)
                try:
                    value = meth() if callable(meth) else meth
                    value = float(np.asarray(value).reshape(-1)[0])
                    if value > 0:
                        if value > 1e-6:
                            value *= 1e-10
                        return value
                except Exception:
                    pass

    if a_lattice_m is None:
        raise RuntimeError("Could not obtain d_hkl and no fallback lattice constant was provided.")

    return float(a_lattice_m) / np.sqrt(float(h) ** 2 + float(k) ** 2 + float(l) ** 2)


def _candidate_objects_from_setup(setup):
    objs = [setup]
    for name in ["crystal", "getCrystal"]:
        if hasattr(setup, name):
            try:
                maybe = getattr(setup, name)
                objs.append(maybe() if callable(maybe) else maybe)
            except Exception:
                pass
    return [obj for obj in objs if obj is not None]


def _get_chi0_from_crystalpy(setup, energy_eV):
    energy_keV = float(energy_eV) / 1e3
    objs = _candidate_objects_from_setup(setup)

    method_names = ["psi0", "Psi0", "chi0", "Chi0", "psiZero", "PsiZero"]
    args_list = [(energy_eV,), (energy_keV,), ()]
    kwargs_list = [
        {"energy": energy_eV},
        {"energy": energy_keV},
        {"energy_in_ev": energy_eV},
        {"energy_in_kev": energy_keV},
        {"photon_energy_ev": energy_eV},
        {"photon_energy_kev": energy_keV},
        {},
    ]

    last_error = None
    for obj in objs:
        try:
            raw = _first_working_call(obj, method_names, args_list=args_list, kwargs_list=kwargs_list)
            return _to_complex_scalar(raw)
        except Exception as exc:
            last_error = exc

    raise RuntimeError(f"Failed to obtain chi0/psi0 from crystalpy. Last error: {last_error}")


def _get_chiH_and_chiHbar_from_crystalpy(setup, energy_eV):
    energy_keV = float(energy_eV) / 1e3
    objs = _candidate_objects_from_setup(setup)

    args_list = [(energy_eV,), (energy_keV,), ()]
    kwargs_list = [
        {"energy": energy_eV},
        {"energy": energy_keV},
        {"energy_in_ev": energy_eV},
        {"energy_in_kev": energy_keV},
        {"photon_energy_ev": energy_eV},
        {"photon_energy_kev": energy_keV},
        {},
    ]

    chiH_names = ["psiH", "PsiH", "chiH", "ChiH", "psi_h", "chi_h"]
    chiHbar_names = [
        "psiHBar", "PsiHBar", "psiHbar", "PsiHbar",
        "chiHBar", "ChiHBar", "chiHbar", "ChiHbar",
        "psi_H_bar", "chi_H_bar"
    ]

    last_error_h = None
    last_error_hbar = None

    for obj in objs:
        try:
            raw_h = _first_working_call(obj, chiH_names, args_list=args_list, kwargs_list=kwargs_list)
            chiH = _to_complex_scalar(raw_h)
        except Exception as exc:
            last_error_h = exc
            continue

        if abs(chiH) > 1e-2:
            raise ValueError(f"Unphysical chiH={chiH}; likely not susceptibility.")

        try:
            raw_hbar = _first_working_call(obj, chiHbar_names, args_list=args_list, kwargs_list=kwargs_list)
            chiHbar = _to_complex_scalar(raw_hbar)

            if abs(chiHbar) > 1e-2:
                raise ValueError(
                    f"Unphysical chiHbar={chiHbar}; likely grabbed structure factor instead of susceptibility."
                )

            return chiH, chiHbar

        except Exception as exc:
            last_error_hbar = exc

        chiHbar = np.conjugate(chiH)
        return chiH, chiHbar

    raise RuntimeError(
        "Failed to obtain chi_H from crystalpy. "
        f"chi_H error: {last_error_h}; chi_-H error: {last_error_hbar}"
    )


def _polarization_factor(theta_rad, polarization="sigma"):
    pol = polarization.lower()
    if pol in ("sigma", "s", "pi/2", "perp"):
        return 1.0
    elif pol in ("pi", "p", "parallel"):
        return abs(np.cos(2.0 * theta_rad))
    else:
        raise ValueError("polarization must be 'sigma' or 'pi'")


def _extinction_length_from_chi(theta_rad, k0, chiH, chiHbar, polarization="sigma"):
    P = _polarization_factor(theta_rad, polarization=polarization)
    prod = chiH * chiHbar

    if abs(prod.imag) < 1e-14 * max(1.0, abs(prod.real)):
        prod = prod.real

    root = np.sqrt(prod)

    if np.real(root) <= 0:
        root = np.sqrt(np.abs(prod))

    Lambda = np.sin(theta_rad) / (k0 * abs(P) * np.real(root))
    return float(Lambda)


def fbd_times_from_crystalpy_full(
    target_photon_energy_keV: float | None = None,
    lambda_fel_m: float | None = None,
    d_crystal_m: float = 100e-6,
    hkl=(2, 2, 0),
    crystal_name: str = "Diamond",
    a_lattice_m: float | None = 3.567e-10,
    asymmetry_angle_rad: float = 0.0,
    gamma0: float | None = None,
    gammaH: float | None = None,
    polarization: str = "sigma",
):
    """
    Fully susceptibility-based version:
    - chi0 from crystalpy
    - chiH, chiHbar from crystalpy
    - extinction length Lambda from dynamical diffraction formula
    """

    if target_photon_energy_keV is None and lambda_fel_m is None:
        raise ValueError("Either target_photon_energy_keV or lambda_fel_m must be provided.")

    if target_photon_energy_keV is not None:
        photon_energy_eV = float(target_photon_energy_keV) * 1.0e3
        lambda_from_energy = h * c / (photon_energy_eV * e)
        if lambda_fel_m is not None and not np.isclose(lambda_fel_m, lambda_from_energy, rtol=1e-10, atol=0.0):
            raise ValueError(
                "Both target_photon_energy_keV and lambda_fel_m were provided, "
                "but they are inconsistent."
            )
        lambda_fel_m = lambda_from_energy
    else:
        lambda_fel_m = float(lambda_fel_m)
        photon_energy_eV = (h * c / (lambda_fel_m * e))

    h_idx, k_idx, l_idx = hkl
    setup = _make_diffraction_setup(
        crystal_name=crystal_name,
        d_crystal_m=d_crystal_m,
        h=h_idx, k=k_idx, l=l_idx,
        asymmetry_angle_rad=asymmetry_angle_rad,
    )

    d_hkl = _get_d_hkl_from_setup_or_fallback(setup, h_idx, k_idx, l_idx, a_lattice_m=a_lattice_m)

    k0 = 2.0 * np.pi / lambda_fel_m
    sin_theta = np.pi / (d_hkl * k0)
    if sin_theta > 1.0:
        raise ValueError(
            f"Bragg condition not satisfied: sin(theta)={sin_theta:.6f} > 1. "
            "Check lambda_fel_m or hkl."
        )

    theta = np.arcsin(sin_theta)

    chi0 = _get_chi0_from_crystalpy(setup, photon_energy_eV)
    chiH, chiHbar = _get_chiH_and_chiHbar_from_crystalpy(setup, photon_energy_eV)

    Lambda = _extinction_length_from_chi(
        theta_rad=theta,
        k0=k0,
        chiH=chiH,
        chiHbar=chiHbar,
        polarization=polarization,
    )

    # Darwin width (FWHM, radians)
    delta_theta = lambda_fel_m / (np.pi * Lambda)

    # convert FWHM -> Gaussian sigma
    sigma = delta_theta / (2.0 * np.sqrt(2.0 * np.log(2.0)))

    if gamma0 is None or gammaH is None:
        # symmetric Bragg default
        gamma0 = np.sin(theta)
        gammaH = -np.sin(theta)

    T_lambda = 2.0 * Lambda / c
    Td = 2.0 * d_crystal_m * (np.sin(theta) ** 2) / (c * abs(gammaH))
    T0 = 2.0 * (Lambda ** 2) / (c * (d_crystal_m / gamma0))
    ts_short = 26.0 * T0

    DeltaE_H_eV = (hbar * c / Lambda) / e
    DeltaE_0_eV = DeltaE_H_eV * d_crystal_m / (2.0 * np.pi * Lambda)

    return {
        "photon_energy_eV": photon_energy_eV,
        "lambda_fel_m": lambda_fel_m,
        "d_hkl_m": d_hkl,
        "theta_rad": theta,
        "theta_deg": np.degrees(theta),
        "gamma0": gamma0,
        "gammaH": gammaH,
        "chi0_real": chi0.real,
        "chi0_imag": chi0.imag,
        "chiH_real": chiH.real,
        "chiH_imag": chiH.imag,
        "chiHbar_real": chiHbar.real,
        "chiHbar_imag": chiHbar.imag,
        "Lambda_m": Lambda,
        "delta_theta_rad": delta_theta,
        "sigma_rad": sigma,
        "T_lambda_fs": T_lambda * 1e15,
        "DeltaE_H_eV": DeltaE_H_eV,
        "DeltaE_0_eV": DeltaE_0_eV,
        "T0_fs": T0 * 1e15,
        "Td_fs": Td * 1e15,
        "ts_short_fs": ts_short * 1e15,
        "polarization_factor": _polarization_factor(theta, polarization),
    }


Eph = 5.0  # photon energy in keV

if __name__ == "__main__":
    res = fbd_times_from_crystalpy_full(
        target_photon_energy_keV=Eph,
        d_crystal_m=100e-6,
        hkl=(1, 1, 1),
        crystal_name="Diamond",
        polarization="sigma",
    )

    print(f"E0       = {res['photon_energy_eV']/1e3:.6f} keV")
    print(f"d_hkl    = {res['d_hkl_m']*1e10:.6f} Å")
    print(f"theta    = {res['theta_deg']:.6f} deg")
    print(f"chi0     = {res['chi0_real']:+.6e} {res['chi0_imag']:+.6e}j")
    print(f"chiH     = {res['chiH_real']:+.6e} {res['chiH_imag']:+.6e}j")
    print(f"chiHbar  = {res['chiHbar_real']:+.6e} {res['chiHbar_imag']:+.6e}j")
    print(f"Lambda   = {res['Lambda_m']*1e6:.6f} um")
    print(f"T_lambda = {res['T_lambda_fs']:.6f} fs")
    print(f"DeltaE_H = {res['DeltaE_H_eV']*1e3:.6f} meV")
    print(f"DeltaE_0 = {res['DeltaE_0_eV']*1e3:.6f} meV")
    print(f"T0       = {res['T0_fs']:.6f} fs")
    print(f"Td       = {res['Td_fs']:.6f} fs")
    print(f"ts_short = {res['ts_short_fs']:.6f} fs")
