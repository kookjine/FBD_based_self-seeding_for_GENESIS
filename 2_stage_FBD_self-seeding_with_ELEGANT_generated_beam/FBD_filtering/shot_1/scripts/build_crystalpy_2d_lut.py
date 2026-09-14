#!/usr/bin/env python3
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.constants import h, c, e

from crystalpy.diffraction.GeometryType import BraggTransmission
from crystalpy.diffraction.DiffractionSetupXraylib import DiffractionSetupXraylib
from crystalpy.diffraction.Diffraction import Diffraction
from crystalpy.util.Vector import Vector
from crystalpy.util.Photon import Photon

from pal_geometry import PalGeometry

try:
    from mpi4py import MPI
except Exception as exc:
    raise RuntimeError(
        "mpi4py import failed. Install mpi4py in the same Python environment used for mpirun/mpiexec."
    ) from exc



def get_d_hkl_from_xraylib_or_fallback(crystal_name: str, hkl: tuple[int, int, int]) -> tuple[float, float]:
    h_idx, k_idx, l_idx = hkl
    root_hkl = np.sqrt(h_idx**2 + k_idx**2 + l_idx**2)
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

    fallback_a = {"diamond": 3.567e-10, "si": 5.431e-10, "ge": 5.658e-10}
    key = str(crystal_name).strip().lower()
    if key not in fallback_a:
        raise RuntimeError(f"Unknown crystal_name={crystal_name!r}")
    a_lattice = fallback_a[key]
    d_hkl = a_lattice / root_hkl
    return a_lattice, d_hkl



def photon_energy_kev_to_lambda(Eph_kev: float) -> float:
    return h * c / (Eph_kev * 1e3 * e)



def infer_bragg_angle_plane(lambda_fel: float, crystal_name: str, hkl: tuple[int, int, int]) -> float:
    _, d_hkl = get_d_hkl_from_xraylib_or_fallback(crystal_name, hkl)
    arg = float(lambda_fel) / (2.0 * d_hkl)
    if not (0.0 < arg <= 1.0):
        raise ValueError(f"Invalid Bragg condition: lambda/(2d)={arg:.6e} for crystal={crystal_name}, hkl={hkl}")
    return np.arcsin(arg)



def plane_angle_to_pitch_angle(theta_plane_rad: float) -> float:
    return 0.5 * np.pi - theta_plane_rad



def pitch_angle_to_plane_angle(alpha_pitch_rad: float) -> float:
    return 0.5 * np.pi - alpha_pitch_rad



def make_direction_vector_from_plane_angle(theta_plane_rad: float) -> Vector:
    return Vector(0.0, np.cos(theta_plane_rad), -np.abs(np.sin(theta_plane_rad)))



def split_indices_contiguous(n_total: int, n_rank: int, rank: int) -> tuple[int, int]:
    base = n_total // n_rank
    rem = n_total % n_rank
    start = rank * base + min(rank, rem)
    stop = start + base + (1 if rank < rem else 0)
    return start, stop



def compute_local_rows(
    theta_plane_local: np.ndarray,
    energy_eV: np.ndarray,
    crystal_name: str,
    hkl: tuple[int, int, int],
    thickness_m: float,
    calculation_method: int,
    use_sigma: bool,
    rank: int,
    local_start: int,
) -> np.ndarray:
    ds = DiffractionSetupXraylib(
        geometry_type=BraggTransmission(),
        crystal_name=str(crystal_name),
        thickness=float(thickness_m),
        miller_h=int(hkl[0]),
        miller_k=int(hkl[1]),
        miller_l=int(hkl[2]),
        asymmetry_angle=0.0,
        azimuthal_angle=0.0,
    )
    diffraction = Diffraction()
    T_local = np.zeros((len(theta_plane_local), len(energy_eV)), dtype=np.complex128)

    t0_local = time.time()
    for ia_local, theta in enumerate(theta_plane_local):
        t0_row = time.time()
        direction = make_direction_vector_from_plane_angle(float(theta))
        for ie, Eev in enumerate(energy_eV):
            photon = Photon(energy_in_ev=float(Eev), direction_vector=direction)
            coeffs = diffraction.calculateDiffractedComplexAmplitudes(ds, photon, calculation_method=calculation_method)
            if use_sigma:
                if "T_sigma" in coeffs:
                    T_local[ia_local, ie] = coeffs["T_sigma"]
                elif "S" in coeffs:
                    T_local[ia_local, ie] = coeffs["S"]
                else:
                    raise KeyError(f"Unexpected crystalpy keys: {list(coeffs.keys())}")
            else:
                if "T_pi" in coeffs:
                    T_local[ia_local, ie] = coeffs["T_pi"]
                else:
                    raise KeyError(f"T_pi not found. Keys: {list(coeffs.keys())}")

        global_ia = local_start + ia_local
        if ia_local == 0:
            print(f"[RANK {rank}] First local pitch row (global {global_ia}) took {time.time() - t0_row:.2f} s", flush=True)
        if ia_local % 10 == 0 or ia_local == len(theta_plane_local) - 1:
            elapsed = time.time() - t0_local
            avg = elapsed / (ia_local + 1)
            eta = avg * (len(theta_plane_local) - ia_local - 1)
            print(
                f"[RANK {rank}] local row {ia_local+1}/{len(theta_plane_local)} "
                f"(global {global_ia+1}) | elapsed={elapsed:.1f} s | ETA={eta:.1f} s",
                flush=True,
            )
    return T_local



def build_2d_complex_lut_pitch_mpi(
    Eph_kev: float = 5.0,
    crystal_name: str = "Diamond",
    hkl: tuple[int, int, int] = (2, 2, 0),
    thickness_m: float = 100e-6,
    e_offset_min_ev: float = -0.5,
    e_offset_max_ev: float = +0.5,
    n_energy: int = 1201,
    pitch_offset_min_urad: float = -100.0,
    pitch_offset_max_urad: float = +100.0,
    n_pitch: int = 401,
    calculation_method: int = 1,
    use_sigma: bool = True,
    use_pal_geometry: bool = True,
    psi_machine_urad: float = 0.0,
    P_eps_rad: float = 0.0,
    R_eps_rad: float = 0.0,
    Y_eps_rad: float = 0.0,
    ezRA_rad: float = 0.0,
    eyRA_rad: float = 0.0,
    ezYA_rad: float = 0.0,
    exYA_rad: float = 0.0,
    theta_offset_urad: float = 0.0,
    psi_offset_urad: float = 0.0,
):
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    t0_total = time.time()

    lambda_fel = photon_energy_kev_to_lambda(Eph_kev)
    theta_B_plane = infer_bragg_angle_plane(lambda_fel, crystal_name, hkl)
    E0_eV = Eph_kev * 1e3

    pal = PalGeometry(
        P_eps=P_eps_rad,
        R_eps=R_eps_rad,
        Y_eps=Y_eps_rad,
        ezRA=ezRA_rad,
        eyRA=eyRA_rad,
        ezYA=ezYA_rad,
        exYA=exYA_rad,
        theta_offset=float(theta_offset_urad) * 1e-6,
        psi_offset=float(psi_offset_urad) * 1e-6,
    )

    psi_machine_rad = float(psi_machine_urad) * 1e-6
    if use_pal_geometry:
        alpha_B_pitch = pal.solve_bragg_pitch(hkl, theta_B_plane, psi_machine_rad=psi_machine_rad)
    else:
        alpha_B_pitch = plane_angle_to_pitch_angle(theta_B_plane)

    energy_offsets_eV = np.linspace(e_offset_min_ev, e_offset_max_ev, int(n_energy), dtype=np.float64)
    energy_eV = E0_eV + energy_offsets_eV
    pitch_offsets_urad = np.linspace(pitch_offset_min_urad, pitch_offset_max_urad, int(n_pitch), dtype=np.float64)
    pitch_offsets_rad = pitch_offsets_urad * 1e-6
    alpha_pitch = alpha_B_pitch + pitch_offsets_rad

    if use_pal_geometry:
        theta_plane = np.array(
            [pal.plane_angle_rad(hkl, theta_machine_rad=a, psi_machine_rad=psi_machine_rad) for a in alpha_pitch],
            dtype=np.float64,
        )
    else:
        theta_plane = pitch_angle_to_plane_angle(alpha_pitch)

    local_start, local_stop = split_indices_contiguous(n_pitch, size, rank)
    theta_plane_local = theta_plane[local_start:local_stop]

    if rank == 0:
        print("[INFO] Starting 2D LUT build in PAL-XFEL pitch convention (MPI)", flush=True)
        print(f"[INFO] crystal={crystal_name}, hkl={hkl}, thickness={thickness_m:.6e} m", flush=True)
        print(f"[INFO] E0={E0_eV:.6f} eV", flush=True)
        print(f"[INFO] Bragg plane angle        = {theta_B_plane:.6e} rad ({np.degrees(theta_B_plane):.6f} deg)", flush=True)
        print(f"[INFO] GUI/motor pitch angle   = {alpha_B_pitch:.6e} rad ({np.degrees(alpha_B_pitch):.6f} deg)", flush=True)
        print(f"[INFO] GUI/motor yaw angle     = {psi_machine_rad:.6e} rad ({np.degrees(psi_machine_rad):.6f} deg)", flush=True)
        print(f"[INFO] use_pal_geometry        = {use_pal_geometry}", flush=True)
        print(f"[INFO] n_pitch={n_pitch}, n_energy={n_energy}, total evals={n_pitch * n_energy}", flush=True)
        print(f"[INFO] MPI ranks={size}", flush=True)

    print(f"[RANK {rank}] assigned pitch rows: [{local_start}, {local_stop}) -> {local_stop - local_start} rows", flush=True)

    T_local = compute_local_rows(
        theta_plane_local=theta_plane_local,
        energy_eV=energy_eV,
        crystal_name=crystal_name,
        hkl=hkl,
        thickness_m=thickness_m,
        calculation_method=calculation_method,
        use_sigma=use_sigma,
        rank=rank,
        local_start=local_start,
    )

    comm.Barrier()
    t_compute_done = time.time()

    local_flat = np.ascontiguousarray(T_local.ravel())
    sendcount = np.array(local_flat.size, dtype=np.int64)
    recvcounts = comm.gather(sendcount, root=0)

    if rank == 0:
        recvcounts = np.array(recvcounts, dtype=np.int64)
        displs = np.zeros(size, dtype=np.int64)
        displs[1:] = np.cumsum(recvcounts[:-1])
        recvbuf = np.empty(np.sum(recvcounts), dtype=np.complex128)
    else:
        displs = None
        recvbuf = None

    mpi_complex = MPI.DOUBLE_COMPLEX
    comm.Gatherv(local_flat, [recvbuf, recvcounts, displs, mpi_complex], root=0)

    lut = None
    if rank == 0:
        T = np.zeros((n_pitch, n_energy), dtype=np.complex128)
        offset = 0
        for r in range(size):
            s_r, e_r = split_indices_contiguous(n_pitch, size, r)
            n_elem = (e_r - s_r) * n_energy
            if n_elem > 0:
                T[s_r:e_r, :] = recvbuf[offset:offset + n_elem].reshape((e_r - s_r, n_energy))
            offset += n_elem

        total_compute_time = t_compute_done - t0_total
        total_wall_time = time.time() - t0_total
        print(f"[DONE] Distributed computation finished in {total_compute_time:.2f} s ({total_compute_time/60:.2f} min)", flush=True)
        print(f"[DONE] Total wall time incl. gather = {total_wall_time:.2f} s ({total_wall_time/60:.2f} min)", flush=True)

        T_abs = np.abs(T)
        T_intensity = T_abs**2
        T_phase = np.angle(T)
        n_edge = max(3, n_energy // 40)
        T_inf = 0.5 * (np.mean(T[:, :n_edge], axis=1) + np.mean(T[:, -n_edge:], axis=1))
        feature = np.abs(T - T_inf[:, None])**2

        lut = {
            "E0_eV": E0_eV,
            "lambda_fel_m": lambda_fel,
            "crystal_name": str(crystal_name),
            "hkl": np.array(hkl, dtype=np.int32),
            "thickness_m": float(thickness_m),
            "calculation_method": int(calculation_method),
            "polarization": "sigma" if use_sigma else "pi",
            "theta_B_plane_rad": float(theta_B_plane),
            "theta_B_plane_deg": float(np.degrees(theta_B_plane)),
            "alpha_B_pitch_rad": float(alpha_B_pitch),
            "alpha_B_pitch_deg": float(np.degrees(alpha_B_pitch)),
            "psi_machine_rad": float(psi_machine_rad),
            "psi_machine_deg": float(np.degrees(psi_machine_rad)),
            "use_pal_geometry": bool(use_pal_geometry),
            "energy_offsets_eV": energy_offsets_eV,
            "energy_eV": energy_eV,
            "pitch_offsets_urad": pitch_offsets_urad,
            "pitch_offsets_rad": pitch_offsets_rad,
            "pitch_angle_rad": alpha_pitch,
            "pitch_angle_deg": np.degrees(alpha_pitch),
            "plane_angle_rad": theta_plane,
            "plane_angle_deg": np.degrees(theta_plane),
            "T_complex_real": T.real,
            "T_complex_imag": T.imag,
            "T_abs": T_abs,
            "T_intensity": T_intensity,
            "T_phase": T_phase,
            "T_inf_real": T_inf.real,
            "T_inf_imag": T_inf.imag,
            "feature": feature,
            "compute_time_sec": total_compute_time,
            "total_wall_time_sec": total_wall_time,
            "mpi_size": size,
        }
    return lut



def save_lut_npz(lut: dict, out_path: str):
    np.savez_compressed(out_path, **lut)
    print(f"[SAVE] LUT saved to: {out_path}")



def plot_map(x, y, z, xlabel, ylabel, title, cbar_label, out_png, cmap="inferno"):
    fig, ax = plt.subplots(figsize=(8.8, 6.2))
    im = ax.imshow(z, origin="lower", aspect="auto", extent=[x[0], x[-1], y[0], y[-1]], cmap=cmap)
    ax.axvline(0.0, color="white", linestyle="--", linewidth=1.0, alpha=0.75)
    ax.axhline(0.0, color="white", linestyle="--", linewidth=1.0, alpha=0.75)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(cbar_label)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    print(f"[SAVE] {out_png}")
    plt.close(fig)



def plot_center_slice(lut: dict, out_png: str):
    idx0 = np.argmin(np.abs(lut["pitch_offsets_urad"]))
    x = lut["energy_offsets_eV"]
    y = lut["feature"][idx0]
    fig, ax = plt.subplots(figsize=(7.0, 6.0))
    ax.plot(x, y, linewidth=1.5)
    ax.set_xlabel(r"$E - E_c$ (eV)")
    ax.set_ylabel(r"$|T(E,\alpha)-T(\infty,\alpha)|^2$")
    ax.set_title(r"central pitch slice ($\Delta\alpha \approx 0$)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    print(f"[SAVE] {out_png}")
    plt.close(fig)



if __name__ == "__main__":
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    t0_script = time.time()

    Eph_kev = 5.0
    crystal_name = "Diamond"
    hkl = (2, 2, 0)
    thickness_m = 100e-6
    e_offset_min_ev = -10.0
    e_offset_max_ev = +10.0
    n_energy = 1001
    pitch_offset_min_urad = -100.0
    pitch_offset_max_urad = +100.0
    n_pitch = 1001
    calculation_method = 1
    use_sigma = True

    out_dir = Path(__file__).resolve().parent / "lut2d_pitch_output"
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    comm.Barrier()

    out_npz = out_dir / "crystalpy_2d_complex_lut_pitch_sigma.npz"

    lut = build_2d_complex_lut_pitch_mpi(
        Eph_kev=Eph_kev,
        crystal_name=crystal_name,
        hkl=hkl,
        thickness_m=thickness_m,
        e_offset_min_ev=e_offset_min_ev,
        e_offset_max_ev=e_offset_max_ev,
        n_energy=n_energy,
        pitch_offset_min_urad=pitch_offset_min_urad,
        pitch_offset_max_urad=pitch_offset_max_urad,
        n_pitch=n_pitch,
        calculation_method=calculation_method,
        use_sigma=use_sigma,
    )

    if rank == 0:
        save_lut_npz(lut, str(out_npz))
        print(f"E0                    = {lut['E0_eV']:.6f} eV")
        print(f"lambda_fel            = {lut['lambda_fel_m']:.6e} m")
        print(f"Bragg plane angle     = {lut['theta_B_plane_rad']:.6e} rad ({lut['theta_B_plane_deg']:.6f} deg)")
        print(f"GUI/motor pitch angle = {lut['alpha_B_pitch_rad']:.6e} rad ({lut['alpha_B_pitch_deg']:.6f} deg)")
        print(f"GUI/motor yaw angle   = {lut['psi_machine_rad']:.6e} rad ({lut['psi_machine_deg']:.6f} deg)")
        print(f"compute time          = {lut['compute_time_sec']:.2f} s")
        print(f"total wall time       = {lut['total_wall_time_sec']:.2f} s")
        print(f"mpi ranks             = {lut['mpi_size']}")

        x = lut["energy_offsets_eV"]
        y = lut["pitch_offsets_urad"]
        plot_map(x, y, lut["T_intensity"], r"$E - E_c$ (eV)", r"pitch offset $\Delta\alpha$ ($\mu$rad)", "2D complex LUT in pitch convention: |T|^2", r"$|T|^2$", str(out_dir / "lut2d_pitch_T_intensity.png"), cmap="viridis")
        plot_map(x, y, lut["T_abs"], r"$E - E_c$ (eV)", r"pitch offset $\Delta\alpha$ ($\mu$rad)", "2D complex LUT in pitch convention: |T|", r"$|T|$", str(out_dir / "lut2d_pitch_T_abs.png"), cmap="magma")
        plot_map(x, y, lut["T_phase"], r"$E - E_c$ (eV)", r"pitch offset $\Delta\alpha$ ($\mu$rad)", "2D complex LUT in pitch convention: phase(T)", r"$\arg(T)$", str(out_dir / "lut2d_pitch_T_phase.png"), cmap="twilight")
        plot_map(x, y, lut["feature"], r"$E - E_c$ (eV)", r"pitch offset $\Delta\alpha$ ($\mu$rad)", r"2D feature map in pitch convention: $|T(E,\alpha)-T(\infty,\alpha)|^2$", r"$|T-T_\infty|^2$", str(out_dir / "lut2d_pitch_feature.png"), cmap="inferno")
        plot_center_slice(lut, str(out_dir / "lut2d_pitch_center_slice.png"))

        total_script_time = time.time() - t0_script
        print(f"[TOTAL SCRIPT TIME] {total_script_time:.2f} s ({total_script_time/60:.2f} min)")

    sys.stdout.flush()
    sys.stderr.flush()
