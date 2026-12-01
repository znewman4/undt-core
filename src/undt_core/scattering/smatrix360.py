"""Full-circle, multi-mode 2D scattering matrices (S-matrices): storage, interpolation, rotation.

Conventions follow Bristol's arim (``arim.scat``), so tables can be compared with, and built
from, arim directly; see ``docs/smatrix360.md`` for the full statement and derivations.

* Modes: ``"LL"``, ``"LT"``, ``"TL"``, ``"TT"``; first letter = incident mode, second =
  scattered mode, ``T`` = transverse (shear, S).
* Angles: ``n`` values uniformly spaced on [-pi, pi) (:func:`make_angles`), measured in the
  scatterer's own frame. ``phi_in`` is the direction the incident wave comes FROM (scatterer
  to source) and ``phi_out`` the direction to the receiver, so pulse-echo is ``phi_in == phi_out``.
* Array layout: ``s[mode][k, j_out, i_in]`` (frequency, outgoing, incident), as arim. NB this
  is the opposite order to :class:`undt_core.scattering.fe_farfield.SMatrixTable` ``[f, tx, rx]``.
* Normalisation: a unit-amplitude incident plane wave of mode p gives the scattered far field
  ``S_pq sqrt(lambda_q / r) exp(i k_q r)`` of mode q; time dependence ``exp(-i omega t)``.
* Accuracy warnings: ``meta["accuracy_warnings"]`` lists (modes, frequency band, message) known to
  be less accurate (e.g. from a mesh-convergence spot check); :meth:`SMatrix360.interpolate` emits
  :class:`SMatrixAccuracyWarning` whenever a query touches one.
"""
from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass, field

import numpy as np

MODES = ("LL", "LT", "TL", "TT")
WARNINGS_KEY = "accuracy_warnings"


class SMatrixAccuracyWarning(UserWarning):
    """A table was queried in a (mode, frequency band) flagged as possibly inaccurate."""


def make_angles(n: int) -> np.ndarray:
    """``n`` angles (rad) uniformly spaced on [-pi, pi), endpoint excluded (as ``arim.scat.make_angles``)."""
    return np.linspace(-np.pi, np.pi, n, endpoint=False)


def wrap_angle(phi) -> np.ndarray:
    """Map any angle (rad) onto [-pi, pi)."""
    return (np.asarray(phi, float) + np.pi) % (2 * np.pi) - np.pi


@dataclass
class SMatrix360:
    """Complex S-matrices of one scatterer on a full-circle angle grid, for one or more modes.

    Attributes
    ----------
    freqs : (nf,) frequencies, Hz
    angles : (n,) angle grid, rad; must equal ``make_angles(n)``
    s : dict mode -> (nf, n, n) complex array, indexed ``[k, j_out, i_in]``
    c_l, c_s : wave speeds of the host medium, m/s (needed for wavelengths and wavenumbers)
    meta : free-form provenance (geometry, mesh, checks, code versions); the reserved key
        ``"accuracy_warnings"`` holds flagged (mode, band) entries (:meth:`add_accuracy_warning`)
    """

    freqs: np.ndarray
    angles: np.ndarray
    s: dict
    c_l: float
    c_s: float
    meta: dict = field(default_factory=dict)
    _splines: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self):
        self.freqs = np.atleast_1d(np.asarray(self.freqs, float))
        self.angles = np.asarray(self.angles, float)
        n = self.angles.size
        if n < 4 or not np.allclose(self.angles, make_angles(n), rtol=0, atol=1e-9):
            raise ValueError("angles must equal make_angles(n): uniform on [-pi, pi), endpoint excluded")
        if not self.s:
            raise ValueError("s must contain at least one mode")
        # New dict: never modify the caller's dict in place (aliasing).
        s = {}
        for mode, arr in self.s.items():
            if mode not in MODES:
                raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
            arr = np.asarray(arr, complex)
            if arr.shape != (self.freqs.size, n, n):
                raise ValueError(f"s[{mode!r}] has shape {arr.shape}; expected {(self.freqs.size, n, n)}")
            s[mode] = arr
        self.s = s
        self.meta = copy.deepcopy(dict(self.meta))   # own copy: rotated tables must not share warning lists

    @property
    def n_angles(self) -> int:
        return self.angles.size

    @property
    def step(self) -> float:
        """Angular grid step, rad."""
        return 2 * np.pi / self.n_angles

    # ------------------------------------------------------------------ accuracy warnings
    def add_accuracy_warning(self, modes, f_min: float, f_max: float, message: str, **extra) -> None:
        """Flag ``modes`` over ``[f_min, f_max]`` Hz as possibly inaccurate (stored in ``meta``,
        so it survives :meth:`rotated`, :meth:`save` and :meth:`load`)."""
        modes = [modes] if isinstance(modes, str) else list(modes)
        bad = [m for m in modes if m not in MODES]
        if bad:
            raise ValueError(f"unknown modes {bad}; expected some of {MODES}")
        if not f_min <= f_max:
            raise ValueError("f_min must not exceed f_max")
        self.meta.setdefault(WARNINGS_KEY, []).append(
            {"modes": modes, "f_min_hz": float(f_min), "f_max_hz": float(f_max), "message": str(message), **extra})

    def accuracy_warnings_for(self, mode: str, freqs=None) -> list:
        """The stored warnings that cover ``mode`` at any of ``freqs`` (default: the table's)."""
        f = self.freqs if freqs is None else np.atleast_1d(np.asarray(freqs, float))
        return [w for w in self.meta.get(WARNINGS_KEY, [])
                if mode in w["modes"] and np.any((f >= w["f_min_hz"]) & (f <= w["f_max_hz"]))]

    # ------------------------------------------------------------------ interpolation
    _PAD = 3  # grid points copied across the +-pi seam on each side before fitting the spline

    def interpolate(self, mode: str, phi_in, phi_out, freqs=None) -> np.ndarray:
        """``S_mode`` at arbitrary angles (any real values; wrapped onto the circle).

        ``phi_in`` and ``phi_out`` must broadcast together; the result has shape
        ``(nf, *broadcast_shape)``. Angles: periodic cubic spline (real and imaginary parts
        separately) on the wrap-padded grid. Frequencies: the table's own if ``freqs`` is None,
        otherwise linear interpolation between table frequencies and 0 outside the table. Splines are
        fitted only at the table frequencies needed and cached on the table (:meth:`clear_cache`).
        """
        if mode not in self.s:
            raise KeyError(f"mode {mode!r} not in this table (has {sorted(self.s)})")
        for w in self.accuracy_warnings_for(mode, freqs):
            warnings.warn(f"S_{mode} queried in a flagged band {w['f_min_hz'] / 1e6:.3g}-{w['f_max_hz'] / 1e6:.3g} MHz: "
                          f"{w['message']}", SMatrixAccuracyWarning, stacklevel=2)
        p_in, p_out = np.broadcast_arrays(wrap_angle(phi_in), wrap_angle(phi_out))
        nf = self.freqs.size
        if freqs is None:
            return np.stack([self._eval(mode, k, p_in, p_out) for k in range(nf)])
        f = np.atleast_1d(np.asarray(freqs, float))
        out = np.zeros((f.size,) + p_in.shape, complex)
        if nf == 1:
            hit = np.isclose(f, self.freqs[0])
            if hit.any():
                out[hit] = self._eval(mode, 0, p_in, p_out)
            return out
        inside = (f >= self.freqs[0]) & (f <= self.freqs[-1])
        j = np.clip(np.searchsorted(self.freqs, f[inside]), 1, nf - 1)
        w = ((f[inside] - self.freqs[j - 1]) / (self.freqs[j] - self.freqs[j - 1])).reshape((-1,) + (1,) * p_in.ndim)
        vals = {k: self._eval(mode, k, p_in, p_out) for k in np.unique(np.concatenate([j - 1, j]))}
        out[inside] = np.stack([vals[a] for a in j - 1]) * (1 - w) + np.stack([vals[b] for b in j]) * w
        return out

    def _eval(self, mode: str, k: int, p_in, p_out) -> np.ndarray:
        """Periodic cubic spline of ``s[mode][k]`` (fitted once per table, mode and frequency; cached)."""
        key = (mode, int(k))
        if key not in self._splines:
            from scipy.interpolate import RectBivariateSpline
            p = self._PAD
            a = self.angles
            a_ext = np.concatenate([a[-p:] - 2 * np.pi, a, a[:p] + 2 * np.pi])
            s_ext = np.pad(self.s[mode][k], ((p, p), (p, p)), mode="wrap")         # [out, in]
            self._splines[key] = (RectBivariateSpline(a_ext, a_ext, s_ext.real, kx=3, ky=3),
                                  RectBivariateSpline(a_ext, a_ext, s_ext.imag, kx=3, ky=3))
        re, im = self._splines[key]
        return re.ev(p_out, p_in) + 1j * im.ev(p_out, p_in)

    def clear_cache(self) -> None:
        """Forget fitted splines (needed only if ``s`` is modified in place after interpolating)."""
        self._splines.clear()

    # ------------------------------------------------------------------ rotation
    def rotated(self, phi: float) -> "SMatrix360":
        """The S-matrices of the same scatterer rotated by ``phi`` (rad, positive in the sense of
        increasing angle): ``S'(phi_in, phi_out) = S(phi_in - phi, phi_out - phi)``.

        Implemented as a band-limited (Fourier) shift along both angle axes, as
        ``arim.scat.rotate_matrix``; exact for rotations by whole grid steps (then identical to
        ``np.roll``) and for tables that are band-limited in angle.
        """
        n = self.n_angles
        nu = np.fft.fftfreq(n, d=self.step)                     # cycles per radian
        shift = np.exp(-2j * np.pi * (nu[:, None] + nu[None, :]) * phi)
        s = {m: np.fft.ifft2(np.fft.fft2(a, axes=(1, 2)) * shift, axes=(1, 2)) for m, a in self.s.items()}
        meta = dict(self.meta)
        meta["rotation_rad"] = float(meta.get("rotation_rad", 0.0) + phi)
        return SMatrix360(freqs=self.freqs.copy(), angles=self.angles.copy(), s=s, c_l=self.c_l, c_s=self.c_s,
                          meta=meta)

    # ------------------------------------------------------------------ construction from a function
    @classmethod
    def from_function(cls, func, freqs, n_angles: int, *, c_l: float, c_s: float, modes=MODES,
                      meta: dict | None = None) -> "SMatrix360":
        """Tabulate ``func(phi_in, phi_out, f) -> {mode: values}`` on ``make_angles(n_angles)``.

        ``func`` has the signature of arim's ``Scattering2d`` objects (and of
        ``arim.scat.crack_2d_scat`` / ``sdh_2d_scat`` with the material bound), so an arim
        reference table is ``SMatrix360.from_function(arim_obj, ...)``.
        """
        a = make_angles(n_angles)
        p_in, p_out = np.meshgrid(a, a, indexing="xy")        # p_in[j, i] = a[i], p_out[j, i] = a[j]
        freqs = np.atleast_1d(np.asarray(freqs, float))
        s = {m: np.empty((freqs.size, n_angles, n_angles), complex) for m in modes}
        for k, f in enumerate(freqs):
            vals = func(p_in, p_out, f)
            for m in modes:
                s[m][k] = vals[m]
        return cls(freqs=freqs, angles=a, s=s, c_l=c_l, c_s=c_s, meta=dict(meta or {}))

    # ------------------------------------------------------------------ HDF5
    CONVENTION = ("s/<mode>[k, j_out, i_in]; modes LL LT TL TT (T = shear); angles make_angles(n) on [-pi, pi), "
                  "scatterer frame; phi_in = direction FROM which the incident wave comes, phi_out = direction "
                  "to the receiver; unit incident plane wave -> scattered S sqrt(lambda_q/r) exp(i k_q r); "
                  "exp(-i omega t). As arim.scat.")

    def save(self, path, *, dtype=np.complex64, compression_level: int = 4) -> None:
        """Write to HDF5 (complex64 by default; gzip). The convention string is stored as an attribute."""
        import json
        from pathlib import Path

        import h5py

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as f:
            f["freqs"] = self.freqs
            f["angles"] = self.angles
            for m, a in self.s.items():
                f.create_dataset(f"s/{m}", data=a.astype(dtype), compression="gzip",
                                 compression_opts=compression_level)
            f.attrs["c_l"] = self.c_l
            f.attrs["c_s"] = self.c_s
            f.attrs["convention"] = self.CONVENTION
            f.attrs["format"] = "undt_core.SMatrix360/1"
            f.attrs["meta"] = json.dumps(self.meta)

    @classmethod
    def load(cls, path) -> "SMatrix360":
        import json

        import h5py

        with h5py.File(path, "r") as f:
            if f.attrs.get("format") != "undt_core.SMatrix360/1":
                raise ValueError(f"{path}: not an SMatrix360 file (format {f.attrs.get('format')!r})")
            return cls(freqs=f["freqs"][()], angles=f["angles"][()],
                       s={m: f[f"s/{m}"][()].astype(complex) for m in f["s"]},
                       c_l=float(f.attrs["c_l"]), c_s=float(f.attrs["c_s"]), meta=json.loads(f.attrs["meta"]))
