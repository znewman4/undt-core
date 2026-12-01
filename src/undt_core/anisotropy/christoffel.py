"""Plane-wave velocities of a transversely isotropic (TI) solid in a plane containing its symmetry axis.

Used for austenitic weld metal (Nowers et al. 2014, 2016: TI stiffness, symmetry axis = grain axis, in-plane
rotation by the grain angle). See ``docs/anisotropy_raytracing.md`` for the derivation and checks.

Notation (2D, the x-z plane, z = depth):
* ``axis`` - angle of the TI symmetry axis (Voigt index 3, constant c33) from +x towards +z, rad.
* ``theta`` - propagation-direction angle (wave normal for phase quantities, energy direction for group
  quantities) from +x towards +z, rad.
* ``psi = theta - axis`` - angle between the direction and the symmetry axis.

In a plane containing the axis the quasi-longitudinal (qP) and quasi-shear (qSV) waves decouple from SH and
depend only on c11, c13, c33, c44 (Voigt):

    rho v^2 = 1/2 [ (c11 + c44) s^2 + (c33 + c44) c^2  +/-  sqrt( ((c11 - c44) s^2 - (c33 - c44) c^2)^2
                                                                  + 4 (c13 + c44)^2 s^2 c^2 ) ],
    s = sin psi, c = cos psi;  + for qP, - for qSV.

Group (energy) velocity: |v_g| = sqrt(v^2 + (dv/dpsi)^2) at the group angle psi + atan((dv/dpsi) / v).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TIStiffness:
    """In-plane TI constants (Pa) and density (kg/m^3); c12, c66 kept for the full tensor (out-of-plane)."""
    c11: float
    c13: float
    c33: float
    c44: float
    rho: float
    c12: float | None = None
    c66: float | None = None

    def voigt(self) -> np.ndarray:
        """Full 6x6 Voigt matrix (needs c12; c66 defaults to (c11 - c12) / 2)."""
        if self.c12 is None:
            raise ValueError("c12 is needed for the full stiffness")
        c66 = self.c66 if self.c66 is not None else (self.c11 - self.c12) / 2
        C = np.zeros((6, 6))
        C[0, 0] = C[1, 1] = self.c11
        C[2, 2] = self.c33
        C[0, 1] = C[1, 0] = self.c12
        C[0, 2] = C[2, 0] = C[1, 2] = C[2, 1] = self.c13
        C[3, 3] = C[4, 4] = self.c44
        C[5, 5] = c66
        return C


def phase_velocity(psi, st: TIStiffness, mode: str = "qP") -> np.ndarray:
    """Phase velocity at angle ``psi`` between the wave normal and the symmetry axis."""
    s2, c2 = np.sin(psi) ** 2, np.cos(psi) ** 2
    a = (st.c11 + st.c44) * s2 + (st.c33 + st.c44) * c2
    b = np.sqrt(((st.c11 - st.c44) * s2 - (st.c33 - st.c44) * c2) ** 2 + 4 * (st.c13 + st.c44) ** 2 * s2 * c2)
    sgn = {"qP": 1.0, "qSV": -1.0}[mode]
    return np.sqrt((a + sgn * b) / (2 * st.rho))


def group_velocity(psi, st: TIStiffness, mode: str = "qP", dpsi: float = 1e-6):
    """``(|v_g|, group angle - axis)`` for the wave normal at ``psi`` from the symmetry axis."""
    v = phase_velocity(psi, st, mode)
    dv = (phase_velocity(psi + dpsi, st, mode) - phase_velocity(psi - dpsi, st, mode)) / (2 * dpsi)
    return np.sqrt(v ** 2 + dv ** 2), psi + np.arctan2(dv, v)


class RayVelocity:
    """Velocity along a direction ``theta`` in a TI medium with symmetry axis ``axis``, vectorised.

    ``kind="phase"``: Christoffel phase velocity with the wave normal along ``theta`` (Nowers 2014, 2016 Eq. 9).
    ``kind="group"``: the group velocity whose energy direction is ``theta`` (Fermat-consistent ray velocity),
    from a table of the group surface inverted by interpolation (single-valued for qP: convex slowness curve).
    """

    def __init__(self, st: TIStiffness, kind: str = "phase", mode: str = "qP", n_table: int = 7201):
        if kind not in ("phase", "group"):
            raise ValueError("kind must be 'phase' or 'group'")
        self.st, self.kind, self.mode = st, kind, mode
        if kind == "group":
            psi = np.linspace(-np.pi, np.pi, n_table)
            vg, ang = group_velocity(psi, st, mode)
            ang = np.unwrap(ang)
            if np.any(np.diff(ang) <= 0):
                raise ValueError("group angle not monotonic in the phase angle (cusps): group inversion invalid")
            self._ang, self._vg = ang, vg

    def __call__(self, theta, axis) -> np.ndarray:
        psi = np.asarray(theta, float) - np.asarray(axis, float)
        if self.kind == "phase":
            return phase_velocity(psi, self.st, self.mode)
        p = (psi + np.pi) % (2 * np.pi) - np.pi
        return np.interp(p, self._ang, self._vg, period=2 * np.pi)


_VOIGT = {(0, 0): 0, (1, 1): 1, (2, 2): 2, (1, 2): 3, (2, 1): 3, (0, 2): 4, (2, 0): 4, (0, 1): 5, (1, 0): 5}


def christoffel_velocities(C: np.ndarray, n: np.ndarray, rho: float) -> np.ndarray:
    """All three phase velocities (descending) for wave normal ``n`` (3-vector) from the full Voigt stiffness."""
    G = np.zeros((3, 3))
    for i in range(3):
        for k in range(3):
            G[i, k] = sum(C[_VOIGT[(i, j)], _VOIGT[(k, l)]] * n[j] * n[l] for j in range(3) for l in range(3))
    return np.sqrt(np.sort(np.linalg.eigvalsh(G))[::-1] / rho)
