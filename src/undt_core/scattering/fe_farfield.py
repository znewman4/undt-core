"""Far-field L amplitudes and scattering matrices from local FE models (discrete Huygens projection).

Used with the BristolFE helpers ``matlab/bristolfe/undt_fe_commutator.m`` and
``undt_fe_run_plane_wave_scattering.m``; see ``docs/model_b_smatrix_fmc.md``.

Conventions
-----------
* 2D plane strain, time dependence ``exp(-i omega t)``. Spectra are therefore
  ``X(omega) = sum_t x(t) exp(+i omega t) dt`` (:func:`physics_dft`), the complex conjugate
  of NumPy's FFT convention at positive frequency.
* FE DoFs are in BristolFE's frame (x, y) with y = -z; directions passed in are (x, z) unit
  vectors with z = depth, and are converted internally.
* Far-field amplitude ``A(s, omega)``: the L part of a radiated field is
  ``u ~ A sqrt(lambda_L / r) exp(i k_L r) s`` in the outgoing direction ``s``.

Projection
----------
For a field ``u`` radiated by sources ``f`` inside a node mask W, and the commutator
``C = K W - W K`` of that mask, discrete reciprocity gives ``(C U)^T u = U^T f`` for any
free-field ``U`` (BristolFE's explicit solver uses a lumped mass, which commutes with W).
With ``U = -s exp(-i k s.x)`` the far field of a line force ``F e`` in an infinite medium,
``A = exp(i pi/4) (e.s) F / (4 pi rho c_L^2)``, generalises to

    A(s) = -exp(i pi/4) / (4 pi rho c_L^2) * (C U_s)^T u.

The residual of the analytical ``U_s`` in the discrete equations (numerical dispersion) is
the main error; it is measured by the point-force test and the two-contour comparison.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp


def physics_dft(records: np.ndarray, time: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """``X(f) = sum_t x(t) exp(+2 pi i f t) dt`` along the last axis (uniform ``time``)."""
    time = np.asarray(time, float)
    dt = float(time[1] - time[0])
    kernel = np.exp(2j * np.pi * np.outer(time, np.asarray(freqs, float))) * dt
    return np.asarray(records) @ kernel


def hann_toneburst(t: np.ndarray, f0: float, n_cycles: float) -> np.ndarray:
    """BristolFE ``fn_hann_pulse`` shape centred on t = 0: Hann envelope x sin(2 pi f0 t)."""
    T = n_cycles / f0
    t = np.asarray(t, float)
    env = 0.5 * (1 + np.cos(2 * np.pi * t / T)) * (np.abs(t) <= T / 2)
    return env * np.sin(2 * np.pi * f0 * t)


def hann_toneburst_spectrum(freqs: np.ndarray, f0: float, n_cycles: float, t_centre: float = 0.0,
                            n_samples: int = 4001) -> np.ndarray:
    """Physics-convention spectrum of ``hann_toneburst(t - t_centre)`` (accurate quadrature)."""
    T = n_cycles / f0
    tau = np.linspace(-T / 2, T / 2, n_samples)
    w = np.full(n_samples, tau[1] - tau[0])
    w[[0, -1]] /= 2
    g = hann_toneburst(tau, f0, n_cycles) * w
    return np.exp(2j * np.pi * np.asarray(freqs) * t_centre) * (np.exp(2j * np.pi * np.outer(freqs, tau)) @ g)


def transverse_dirs(out_dirs_xz: np.ndarray) -> np.ndarray:
    """Shear (T) polarisation unit vectors for outgoing directions ``s`` (x, z): ``t = (-s_z, s_x)``.

    If ``s`` has polar angle ``a`` measured from +x towards +z, ``s = (cos a, sin a)`` and
    ``t = (-sin a, cos a)``, i.e. ``s`` rotated by +90 deg in the same angular sense. This sign
    fixes the sign of every LT / TL S-matrix entry (see docs/smatrix360.md).
    """
    s = np.asarray(out_dirs_xz, float)
    return np.column_stack([-s[:, 1], s[:, 0]])


DISPERSION_F_REF = 2.0e6   # Hz; reference frequency of the projection dispersion model


def farfield_amplitude(C: sp.spmatrix, dof_xy: np.ndarray, dof: np.ndarray, spectra: np.ndarray,
                       freqs: np.ndarray, out_dirs_xz: np.ndarray, pol_xz: np.ndarray, c: float,
                       rho: float, eps=None, f_ref: float = DISPERSION_F_REF) -> np.ndarray:
    """Far-field amplitudes of one bulk mode (speed ``c``, polarisation ``pol``) of recorded FE spectra.

    Discrete reciprocity ``(C U)^T u = U^T f`` with the receiving field
    ``U = -pol exp(-i k s.x)``, ``k = omega / c``, gives the amplitude ``A`` of the field
    ``u ~ A sqrt(lambda/r) exp(i k r) pol`` radiated along ``s``:
    ``A = -exp(i pi/4) / (4 pi rho c^2) (C U)^T u``.
    L: ``pol = s``, ``c = c_L``; T: ``pol = transverse_dirs(s)``, ``c = c_S``.

    Mesh dispersion: with ``eps`` (one value per direction) the kernel uses the FE wavenumber
    ``k_FE(f, s) = (omega / c) (1 + eps(s) (f / f_ref)^2)`` instead of ``omega / c``, so that ``U``
    nearly satisfies the discrete equations (see :func:`fit_projection_dispersion`). The
    amplitude scale keeps the continuum ``c``.

    Args:
        C: commutator of the monitor mask, in the recorded-DoF space (n, n).
        dof_xy: FE (x, y) position of each recorded DoF's node, (n, 2).
        dof: FE DoF number of each recorded DoF (1 = x, 2 = y), (n,).
        spectra: physics-convention spectra, (..., n, nf).
        freqs: frequencies [Hz], (nf,).
        out_dirs_xz: outgoing unit vectors (x, z), (nd, 2).
        pol_xz: polarisation unit vectors (x, z) for each direction, (nd, 2).

    Returns:
        ``A`` with shape (..., nd, nf).
    """
    spectra = np.asarray(spectra)
    lead = spectra.shape[:-2]
    n, nf = spectra.shape[-2:]
    v = np.asarray(C.T @ spectra.reshape(-1, n, nf).transpose(1, 0, 2).reshape(n, -1))
    v = v.reshape(n, -1, nf)                                   # (n, batch, nf)
    s = np.asarray(out_dirs_xz, float)
    p = np.asarray(pol_xz, float)
    s_fe = np.column_stack([s[:, 0], -s[:, 1]])               # (nd, 2) in FE (x, y), y = -z
    p_fe = np.column_stack([p[:, 0], -p[:, 1]])
    comp = -p_fe[:, np.asarray(dof) - 1]                       # (nd, n)
    proj = s_fe @ np.asarray(dof_xy, float).T                  # (nd, n)  s.x
    scale = -np.exp(1j * np.pi / 4) / (4 * np.pi * rho * c ** 2)
    eps = np.zeros(s.shape[0]) if eps is None else np.broadcast_to(np.asarray(eps, float), (s.shape[0],))
    out = np.empty((v.shape[1], s.shape[0], nf), complex)
    for i, f in enumerate(np.asarray(freqs, float)):
        k = 2 * np.pi * f / c * (1 + eps * (f / f_ref) ** 2)  # (nd,)
        E = comp * np.exp(-1j * k[:, None] * proj)             # (nd, n)
        out[:, :, i] = (E @ v[:, :, i]).T * scale
    return out.reshape(*lead, s.shape[0], nf)


def farfield_l_amplitude(C, dof_xy, dof, spectra, freqs, out_dirs_xz, c_l, rho, eps=None):
    """Far-field L amplitudes (``farfield_amplitude`` with ``pol = s``, ``c = c_L``)."""
    return farfield_amplitude(C, dof_xy, dof, spectra, freqs, out_dirs_xz, out_dirs_xz, c_l, rho, eps=eps)


def farfield_s_amplitude(C, dof_xy, dof, spectra, freqs, out_dirs_xz, c_s, rho, eps=None):
    """Far-field shear (T) amplitudes (``pol = transverse_dirs(s)``, ``c = c_S``)."""
    return farfield_amplitude(C, dof_xy, dof, spectra, freqs, out_dirs_xz, transverse_dirs(out_dirs_xz), c_s, rho,
                              eps=eps)


def fit_projection_dispersion(C, dof_xy, dof, point_force_spectra: dict, source_xz, force_spectrum, freqs,
                              out_dirs_xz, pol_xz, c, rho, *, f_ref: float = DISPERSION_F_REF,
                              bound: float = 0.05) -> np.ndarray:
    """Per-direction mesh-dispersion parameter ``eps(s)`` for :func:`farfield_amplitude`.

    Uses the local model's point-force test: ``point_force_spectra`` maps force direction
    ``"x"`` / ``"z"`` (unit line force at ``source_xz``, spectrum ``force_spectrum``) to recorded
    spectra ``(n, nf)``. For each outgoing direction the force whose projection on the
    polarisation is larger is used, and ``eps`` minimises the largest phase error of the
    projected amplitude against :func:`point_force_farfield` over ``freqs`` (bounded search in
    ``[-bound, bound]``). Fit on one monitor contour and check on the other (held out).
    """
    from scipy.optimize import minimize_scalar

    s = np.asarray(out_dirs_xz, float)
    p = np.asarray(pol_xz, float)
    forces = {"x": np.array([1.0, 0.0]), "z": np.array([0.0, 1.0])}
    eps = np.zeros(s.shape[0])
    for i in range(s.shape[0]):
        name = "x" if abs(p[i, 0]) >= abs(p[i, 1]) else "z"
        ref = point_force_farfield(forces[name], source_xz, s[i:i + 1], p[i:i + 1], freqs, force_spectrum, c, rho)[0]

        def worst_phase(e):
            a = farfield_amplitude(C, dof_xy, dof, point_force_spectra[name], freqs, s[i:i + 1], p[i:i + 1], c, rho,
                                   eps=e, f_ref=f_ref)[0]
            return np.abs(np.angle(a / ref)).max()

        eps[i] = minimize_scalar(worst_phase, bounds=(-bound, bound), method="bounded", options={"xatol": 1e-6}).x
    return eps


def point_force_farfield(force_dir_xz, source_xz, out_dirs_xz, pol_xz, freqs, force_spectrum, c, rho):
    """Analytical far-field amplitude of one mode for a line force ``F(omega) e`` at ``source_xz``.

    The 2D Green's tensor of an infinite isotropic solid, far field, splits into
    ``s s^T`` (L, speed c_L) and ``I - s s^T = t t^T`` (T, speed c_S) parts, each
    ``exp(i pi/4) / (4 pi rho c^2) sqrt(lambda/r) exp(i k r)``; projecting the force on the
    polarisation gives ``A = exp(i pi/4) (pol.e) F / (4 pi rho c^2) exp(-i k s.x0)``.
    """
    s = np.asarray(out_dirs_xz, float)
    e = np.asarray(force_dir_xz, float)
    k = 2 * np.pi * np.asarray(freqs) / c
    shift = np.exp(-1j * np.outer(s @ np.asarray(source_xz, float), k))
    return (np.exp(1j * np.pi / 4) / (4 * np.pi * rho * c ** 2)) * (np.asarray(pol_xz, float) @ e)[:, None] \
        * shift * force_spectrum


def point_force_farfield_l(force_dir_xz, source_xz, out_dirs_xz, freqs, force_spectrum, c_l, rho):
    """Analytical L amplitude of a line force ``F(omega) e`` at ``source_xz`` in an infinite medium."""
    return point_force_farfield(force_dir_xz, source_xz, out_dirs_xz, out_dirs_xz, freqs, force_spectrum, c_l, rho)


def point_force_farfield_s(force_dir_xz, source_xz, out_dirs_xz, freqs, force_spectrum, c_s, rho):
    """Analytical shear (T) amplitude of a line force ``F(omega) e`` at ``source_xz`` in an infinite medium."""
    return point_force_farfield(force_dir_xz, source_xz, out_dirs_xz, transverse_dirs(out_dirs_xz), freqs,
                                force_spectrum, c_s, rho)


def element_angle_dirs(theta_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For element-to-flaw ray angles ``theta`` (from +z towards +x): the incident propagation
    directions ``d = (sin, cos)`` and the outgoing directions back to the elements ``s = -d``."""
    th = np.asarray(theta_rad, float)
    d = np.column_stack([np.sin(th), np.cos(th)])
    return d, -d


@dataclass
class SMatrixTable:
    """Complex L-L scattering matrix ``S[f, i_tx, i_rx]`` on a regular angle grid.

    ``angles`` are element-to-flaw ray angles (rad, from +z towards +x) for both axes, so the
    diagonal is pulse-echo and reciprocity is ``S = S^T``. Definition: an incident plane wave
    ``d exp(i k d.(x - centre))`` gives the scattered far field ``S sqrt(lambda_L/r) exp(i k r)``
    towards the receiving element; ``exp(-i omega t)`` convention.
    """

    freqs: np.ndarray
    angles: np.ndarray
    s: np.ndarray
    centre_xz: np.ndarray
    c_l: float
    meta: dict = field(default_factory=dict)

    def interpolate(self, theta_tx, theta_rx, freqs=None, method: str = "cubic") -> np.ndarray:
        """``S`` at arbitrary angles (and frequencies): shape (nf, n_tx, n_rx).

        Angles outside the table raise; frequencies outside it return 0.
        """
        from scipy.interpolate import RectBivariateSpline

        ttx = np.atleast_1d(np.asarray(theta_tx, float))
        trx = np.atleast_1d(np.asarray(theta_rx, float))
        lo, hi = self.angles[0] - 1e-12, self.angles[-1] + 1e-12
        if ttx.min() < lo or trx.min() < lo or ttx.max() > hi or trx.max() > hi:
            raise ValueError("requested angles lie outside the S-matrix table")
        kx = ky = {"linear": 1, "cubic": 3}[method]
        # Sort for the spline evaluation, then undo.
        otx, orx = np.argsort(ttx), np.argsort(trx)
        itx, irx = np.argsort(otx), np.argsort(orx)
        grid = np.empty((self.freqs.size, ttx.size, trx.size), complex)
        for i in range(self.freqs.size):
            re = RectBivariateSpline(self.angles, self.angles, self.s[i].real, kx=kx, ky=ky)(ttx[otx], trx[orx])
            im = RectBivariateSpline(self.angles, self.angles, self.s[i].imag, kx=kx, ky=ky)(ttx[otx], trx[orx])
            grid[i] = (re + 1j * im)[np.ix_(itx, irx)]
        if freqs is None:
            return grid
        freqs = np.asarray(freqs, float)
        out = np.zeros((freqs.size, ttx.size, trx.size), complex)
        inside = (freqs >= self.freqs[0]) & (freqs <= self.freqs[-1])
        j = np.clip(np.searchsorted(self.freqs, freqs[inside]), 1, self.freqs.size - 1)
        w = ((freqs[inside] - self.freqs[j - 1]) / (self.freqs[j] - self.freqs[j - 1]))[:, None, None]
        out[inside] = grid[j - 1] * (1 - w) + grid[j] * w
        return out

    def save(self, path: str | Path) -> None:
        import h5py, json
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as f:
            f["freqs"] = self.freqs
            f["angles"] = self.angles
            f.create_dataset("s", data=self.s.astype(np.complex64), compression="gzip", compression_opts=4)
            f["centre_xz"] = self.centre_xz
            f.attrs["c_l"] = self.c_l
            f.attrs["convention"] = ("S[f, tx, rx]; angles = element-to-flaw ray angles from +z towards +x; "
                                     "incident d exp(i k d.(x - centre)), scattered S sqrt(lambda/r) exp(i k r); "
                                     "exp(-i omega t)")
            f.attrs["meta"] = json.dumps(self.meta)

    @classmethod
    def load(cls, path: str | Path) -> "SMatrixTable":
        import h5py, json
        with h5py.File(path, "r") as f:
            return cls(freqs=f["freqs"][()], angles=f["angles"][()], s=f["s"][()].astype(complex),
                       centre_xz=f["centre_xz"][()], c_l=float(f.attrs["c_l"]),
                       meta=json.loads(f.attrs.get("meta", "{}")))
