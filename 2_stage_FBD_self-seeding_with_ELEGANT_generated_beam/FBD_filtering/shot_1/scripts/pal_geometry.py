from __future__ import annotations

import numpy as np


def normalize(v: np.ndarray | list[float] | tuple[float, ...]) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).reshape(3)
    nrm = np.linalg.norm(arr)
    if not np.isfinite(nrm) or nrm == 0.0:
        raise ValueError(f"Cannot normalize vector: {v}")
    return arr / nrm


def rot_x(angle_rad: float) -> np.ndarray:
    c = np.cos(angle_rad)
    s = np.sin(angle_rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rot_y(angle_rad: float) -> np.ndarray:
    c = np.cos(angle_rad)
    s = np.sin(angle_rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_z(angle_rad: float) -> np.ndarray:
    c = np.cos(angle_rad)
    s = np.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def rot_axis(axis: np.ndarray | list[float] | tuple[float, ...], angle_rad: float) -> np.ndarray:
    x, y, z = normalize(axis)
    c = np.cos(angle_rad)
    s = np.sin(angle_rad)
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ],
        dtype=np.float64,
    )


class PalGeometry:
    """PAL-XFEL CrystalGUI-style geometry wrapper.

    Angles are in radians.
    The defaults correspond to the formulas shown in the CrystalGUI figure with
    all epsilon offsets set to zero.
    """

    def __init__(
        self,
        P_eps: float = 0.0,
        R_eps: float = 0.0,
        Y_eps: float = 0.0,
        ezRA: float = 0.0,
        eyRA: float = 0.0,
        ezYA: float = 0.0,
        exYA: float = 0.0,
        theta_offset: float = 0.0,
        psi_offset: float = 0.0,
        beam_direction: tuple[float, float, float] = (0.0, 0.0, 1.0),
    ):
        self.P_eps = float(P_eps)
        self.R_eps = float(R_eps)
        self.Y_eps = float(Y_eps)
        self.ezRA = float(ezRA)
        self.eyRA = float(eyRA)
        self.ezYA = float(ezYA)
        self.exYA = float(exYA)
        self.theta_offset = float(theta_offset)
        self.psi_offset = float(psi_offset)
        self.beam_direction = normalize(np.asarray(beam_direction, dtype=np.float64))

    def crystal_orientation_zero(self, hkl: tuple[int, int, int]) -> np.ndarray:
        hkl_vec = normalize(np.asarray(hkl, dtype=np.float64))
        return normalize(
            rot_x(-0.5 * np.pi + self.P_eps)
            @ rot_z(0.25 * np.pi + self.R_eps)
            @ rot_y(self.Y_eps)
            @ hkl_vec
        )

    def pitch_axis(self) -> np.ndarray:
        return normalize(rot_z(self.ezRA) @ rot_y(self.eyRA) @ np.array([1.0, 0.0, 0.0], dtype=np.float64))

    def yaw_axis(self, theta_machine_rad: float) -> np.ndarray:
        theta = float(theta_machine_rad) + self.theta_offset
        return normalize(
            rot_axis(self.pitch_axis(), theta)
            @ rot_z(self.ezYA)
            @ rot_x(0.5 * np.pi + self.exYA)
            @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
        )

    def plane_normal(
        self,
        hkl: tuple[int, int, int],
        theta_machine_rad: float = 0.0,
        psi_machine_rad: float = 0.0,
    ) -> np.ndarray:
        theta = float(theta_machine_rad) + self.theta_offset
        psi = float(psi_machine_rad) + self.psi_offset
        n0 = self.crystal_orientation_zero(hkl)
        n1 = rot_axis(self.pitch_axis(), theta) @ n0
        n2 = rot_axis(self.yaw_axis(theta_machine_rad), psi) @ n1
        return normalize(n2)

    def plane_angle_rad(
        self,
        hkl: tuple[int, int, int],
        theta_machine_rad: float = 0.0,
        psi_machine_rad: float = 0.0,
    ) -> float:
        n = self.plane_normal(hkl, theta_machine_rad=theta_machine_rad, psi_machine_rad=psi_machine_rad)
        mu = float(np.clip(abs(np.dot(self.beam_direction, n)), 0.0, 1.0))
        return float(np.arcsin(mu))

    def solve_bragg_pitch(
        self,
        hkl: tuple[int, int, int],
        target_plane_angle_rad: float,
        psi_machine_rad: float = 0.0,
        theta_min_rad: float = np.deg2rad(-89.0),
        theta_max_rad: float = np.deg2rad(89.0),
        n_scan: int = 20001,
    ) -> float:
        theta_grid = np.linspace(theta_min_rad, theta_max_rad, int(n_scan), dtype=np.float64)
        plane_angles = np.array(
            [self.plane_angle_rad(hkl, theta_machine_rad=t, psi_machine_rad=psi_machine_rad) for t in theta_grid],
            dtype=np.float64,
        )
        err = np.abs(plane_angles - float(target_plane_angle_rad))
        idx = int(np.argmin(err))
        if idx == 0 or idx == len(theta_grid) - 1:
            return float(theta_grid[idx])

        x = theta_grid[idx - 1 : idx + 2]
        y = err[idx - 1 : idx + 2]
        try:
            a, b, _ = np.polyfit(x, y, deg=2)
            if abs(a) > 0.0:
                x_star = -b / (2.0 * a)
                if x[0] <= x_star <= x[-1]:
                    return float(x_star)
        except Exception:
            pass
        return float(theta_grid[idx])
