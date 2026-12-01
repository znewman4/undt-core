"""Assemble a full-circle, four-mode :class:`SMatrix360` from local FE plane-wave scattering runs.

Inputs are the records written by ``matlab/bristolfe/undt_fe_run_plane_wave_scattering.m``
(one run per incident angle and incident mode, cracked and intact models, recorded on the
monitor-contour supports and at the origin node) and the run's setup (monitor commutators,
recorded-DoF positions, point-force test). See ``docs/fe_smatrix360.md`` for the derivation.

For incident mode p (one set of runs) and every scattered mode q:

    A_pq(s, omega)  = far-field projection of the scattered field (cracked - intact), mode q,
                      with the per-direction mesh-dispersion correction eps_q(s) (optional)
    S_pq            = A_pq / G_p(omega),  G_p = incident displacement spectrum along p at the
                      reference point: measured in the intact model at the origin node
                      (optional) or the analytical pulse spectrum.

Incident polarisation (arim's convention): L along the propagation direction d; T along
t(phi_in) = transverse_dirs(-d) = -t(d), the transverse of the direction the wave comes FROM.
The MATLAB runner injects +t(d); the builder accounts for the sign (verified against arim: without
it, TL and TT are exactly sign-flipped).

Angles: an FE run with propagation angle theta (from +z towards +x, direction
d = (sin theta, cos theta)) has phi_in = polar angle of -d = 3 pi / 2 - theta (wrapped), the
direction the wave comes from; outgoing directions are the table grid phi_out, s = (cos phi, sin phi)
in (x, z). The table is in the FE model's (specimen) frame; rotate to a defect frame with
:meth:`SMatrix360.rotated`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from .fe_farfield import (DISPERSION_F_REF, fit_projection_dispersion, hann_toneburst_spectrum, physics_dft,
                          transverse_dirs)
from .smatrix360 import SMatrix360, make_angles, wrap_angle


def incident_phi_in(theta_prop_rad) -> np.ndarray:
    """``phi_in`` (direction the wave comes FROM, polar from +x towards +z) of a plane wave whose
    propagation direction is at ``theta`` from +z towards +x."""
    return wrap_angle(1.5 * np.pi - np.asarray(theta_prop_rad, float))


def polar_dirs(phi) -> np.ndarray:
    """Unit vectors (x, z) at polar angles ``phi`` (from +x towards +z)."""
    phi = np.asarray(phi, float)
    return np.column_stack([np.cos(phi), np.sin(phi)])


def mode_polarisation(mode: str, dirs_xz: np.ndarray) -> np.ndarray:
    """Polarisation of mode ``"L"`` (along the direction) or ``"T"`` (``transverse_dirs``)."""
    return np.asarray(dirs_xz, float) if mode == "L" else transverse_dirs(dirs_xz)


@dataclass
class LocalSetup:
    """What the builder needs from a local run's setup file (FE coordinates are (x, y), y = -z)."""
    monitors: list                 # commutators in recorded-DoF space, (n_rec, n_rec) sparse
    rec_xy: np.ndarray             # (n_rec, 2) FE (x, y) of each recorded DoF's node
    rec_df: np.ndarray             # (n_rec,) 1 = x, 2 = y
    origin_rows: np.ndarray        # rows of the recorded DoFs at the origin node
    origin_xy: np.ndarray          # FE (x, y) of the origin node
    time: np.ndarray               # (nt,) record time axis
    dt_solver: float               # FE time step (force lead correction of the point-force test)
    f0: float
    n_cycles: float
    t_c: float                     # time the incident envelope centre passes the origin
    point_force: dict = field(default_factory=dict)   # "x"/"z" -> (n_rec, nt) records (unit line force g(t - t_c))


def _moments(C: sp.spmatrix, spec: np.ndarray, support: np.ndarray) -> np.ndarray:
    return np.asarray(C.T @ spec)[support]


def _project(v, xy, dof, freqs, dirs, pol, c, rho, eps, f_ref):
    """``A[k, j_out, i_in]`` from commutator moments ``v[n_supp, i_in, k]`` (``farfield_amplitude`` batched)."""
    s_fe = np.column_stack([dirs[:, 0], -dirs[:, 1]])
    p_fe = np.column_stack([pol[:, 0], -pol[:, 1]])
    comp = -p_fe[:, np.asarray(dof) - 1]                     # (nd, n_supp)
    proj = s_fe @ np.asarray(xy, float).T                    # (nd, n_supp)
    scale = -np.exp(1j * np.pi / 4) / (4 * np.pi * rho * c ** 2)
    eps = np.zeros(dirs.shape[0]) if eps is None else np.asarray(eps, float)
    out = np.empty((freqs.size, dirs.shape[0], v.shape[1]), complex)
    for k, f in enumerate(freqs):
        kk = 2 * np.pi * f / c * (1 + eps * (f / f_ref) ** 2)
        out[k] = scale * ((comp * np.exp(-1j * kk[:, None] * proj)) @ v[:, :, k])
    return out


def fit_dispersion(setup: LocalSetup, freqs, out_dirs, rho, c_l, c_s, *, ring: int = 0, f_ref=DISPERSION_F_REF):
    """``{"L": eps_L, "T": eps_T}`` on ``out_dirs`` from the setup's point-force test (contour ``ring``)."""
    F = hann_toneburst_spectrum(freqs, setup.f0, setup.n_cycles, setup.t_c) * np.exp(-2j * np.pi * freqs * setup.dt_solver)
    src = np.array([setup.origin_xy[0], -setup.origin_xy[1]])
    spectra = {n: physics_dft(setup.point_force[n], setup.time, freqs) for n in ("x", "z")}
    return {q: fit_projection_dispersion(setup.monitors[ring], setup.rec_xy, setup.rec_df, spectra, src, F, freqs,
                                         out_dirs, mode_polarisation(q, out_dirs), c, rho, f_ref=f_ref)
            for q, c in (("L", c_l), ("T", c_s))}


def assemble_incident_mode(setup: LocalSetup, mode: str, theta_deg, records, freqs, n_angles: int, *, rho, c_l, c_s,
                           eps: dict | None = None, measured_incident: bool = True, rings=(0,),
                           f_ref=DISPERSION_F_REF):
    """Project one incident mode's runs onto the table grid.

    ``records`` yields ``(cracked, intact)`` arrays ``(n_rec, nt)`` in the order of ``theta_deg``.
    Returns ``(S, diag)``: ``S[ring][q]`` arrays ``(nf, n_angles, n_angles)`` ``[k, j_out, i_in]`` for
    q in L, T, and diagnostics (incident-field ratio measured/analytical, tail decay, phi_in).
    """
    theta = np.radians(np.asarray(theta_deg, float))
    phi_in = incident_phi_in(theta)
    grid = make_angles(n_angles)
    col = np.rint((phi_in - grid[0]) / (2 * np.pi / n_angles)).astype(int) % n_angles
    if not np.allclose(wrap_angle(grid[col] - phi_in), 0, atol=1e-9):
        raise ValueError("incident angles do not fall on the table grid")
    if np.unique(col).size != n_angles:
        raise ValueError(f"need one run per grid angle ({n_angles}); got {np.unique(col).size} distinct")
    dirs = polar_dirs(grid)
    c_p = c_l if mode == "L" else c_s
    supports = [np.flatnonzero(np.asarray(abs(setup.monitors[r]).sum(axis=0)).ravel()
                               + np.asarray(abs(setup.monitors[r]).sum(axis=1)).ravel()) for r in rings]
    v = [np.zeros((sup.size, n_angles, freqs.size), np.complex64) for sup in supports]
    ring_rows = np.unique(np.concatenate(supports))
    G_meas = np.zeros((n_angles, freqs.size), complex)
    G_ana = hann_toneburst_spectrum(freqs, setup.f0, setup.n_cycles, setup.t_c)
    x0 = np.array([setup.origin_xy[0], -setup.origin_xy[1]])
    od = setup.rec_df[setup.origin_rows]
    tail_db = np.zeros(n_angles)
    n_seen = 0
    for a, (cracked, intact) in enumerate(records):
        i = col[a]
        scat = cracked - intact
        spec = physics_dft(scat, setup.time, freqs)
        for r, sup in enumerate(supports):
            v[r][:, i, :] = _moments(setup.monitors[rings[r]], spec, sup)
        d = np.array([np.sin(theta[a]), np.cos(theta[a])])
        # Reference polarisation of the incident wave (arim's convention): L along d; T along
        # t(phi_in) = transverse of the direction the wave comes FROM = t(-d) = -t(d). The runner
        # injects +t(d), so T tables carry the sign flip through G (measured and analytical).
        p = d if mode == "L" else transverse_dirs(-d[None, :])[0]
        u0 = intact[setup.origin_rows]                       # rows: FE dofs of the origin node
        p_fe = np.where(od == 1, p[0], -p[1])                # FE y = -z
        along = p_fe @ u0
        G_meas[i] = physics_dft(along, setup.time, freqs) * np.exp(-1j * 2 * np.pi * freqs / c_p * (d @ x0))
        tail = setup.time > setup.time[-1] - 2e-6
        ss = scat[ring_rows]                                  # monitor supports only (the origin node may lie
        tail_db[i] = 20 * np.log10(np.sqrt(np.mean(ss[:, tail] ** 2)) / np.abs(ss).max())   # inside a void)
        n_seen += 1
    if n_seen != theta.size:
        raise ValueError(f"records yielded {n_seen} runs; expected {theta.size}")
    inj_sign = 1.0 if mode == "L" else -1.0                  # injected polarisation . reference polarisation
    G = G_meas if measured_incident else np.broadcast_to(inj_sign * G_ana, G_meas.shape)
    S = []
    for r, sup in enumerate(supports):
        xy, dof = setup.rec_xy[sup], setup.rec_df[sup]
        S_r = {}
        for q, c_q in (("L", c_l), ("T", c_s)):
            A = _project(v[r], xy, dof, freqs, dirs, mode_polarisation(q, dirs), c_q, rho,
                         None if eps is None else eps[q], f_ref)
            S_r[q] = A / G.T[:, None, :]                       # divide column i_in by G[i_in]
        S.append(S_r)
    diag = {"incident_measured_over_analytical": G_meas / (inj_sign * G_ana[None, :]), "tail_dB": tail_db,
            "phi_in": grid, "theta_deg_by_column": np.degrees(theta[np.argsort(col)])}
    return S, diag


def build_smatrix360(parts: dict, freqs, n_angles, *, c_l, c_s, meta=None) -> SMatrix360:
    """Combine ``{"L": S_L, "T": S_T}`` (one ring's ``assemble_incident_mode`` output per incident
    mode) into an :class:`SMatrix360` with keys LL, LT, TL, TT."""
    s = {p + q: arr for p, S_p in parts.items() for q, arr in S_p.items()}   # "LL", "LT", "TL", "TT"
    return SMatrix360(freqs=freqs, angles=make_angles(n_angles), s=s, c_l=c_l, c_s=c_s, meta=dict(meta or {}))
