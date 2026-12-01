"""2D scattering matrix (S-matrix) extraction and HWHM crack sizing, ported from Bristol BRAIN.

Source: ``ndtatbristol/brain1`` @ 439d359 (``Analysis/fn_2d_smatrix_orig_method_wrapper.m``,
``array processing/fn_calc_filter.m``, ``signal-processing/fn_gaussian.m``).

The "orig" (sub-aperture) method, for one focal point p:

1. Gaussian band-pass on the one-sided frequency axis (``fn_calc_filter``), so the filtered
   traces are complex (analytic-like, half amplitude) even though BRAIN sets ``hilbert_on = 0``.
2. Every pair is sampled (linear interpolation, 0 outside the record) at the two-way distance
   ``|e_tx - p| + |e_rx - p|``, giving the matrix q(tx, rx).
3. Optional corrections: multiply by ``sqrt(d_tx d_rx)`` (2D spreading); divide by
   ``cos(theta_tx) cos(theta_rx)`` and ``sinc(w sin(theta) / lambda)`` per element (directivity).
4. ``S = a^T q a``, where column j of the 0/1 matrix ``a`` selects the N-element sub-aperture j.
   Sub-aperture j is assigned the angle ``atan2(x_p - x_centre_j, z_p)`` (from +z toward +x),
   used for both incident and scattered axes.

``brain_compat=True`` reproduces BRAIN exactly, including two quirks:

* n - N sub-apertures (the last window is dropped), and each window's angle is taken from the
  centre ``(x[j] + x[j + N]) / 2``, i.e. half a pitch beyond the window's true centre.
* HWHM lookup clamps are inverted: an HWHM wider than the table returns the LONGEST length (5
  lambda) and one narrower returns the SHORTEST (0.05 lambda).

``brain_compat=False`` uses all n - N + 1 windows with their true centres and monotone clamps.

Coordinates: elements are (x, z), z = depth (array at z = 0 for a contact probe); SI units.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .tfm import tfm_image

#: BRAIN ``fn_crack_length_from_hwhm`` table: column 0 crack length / wavelength, column 1 HWHM
#: of |diag S| [rad]. Copied verbatim from brain1 @ 439d359.
BRAIN_HWHM_TABLE = np.column_stack((
    np.round(np.arange(1, 101) * 0.05, 2),
    [0.9460, 0.9193, 0.9014, 0.8836, 0.8657, 0.8300, 0.7586, 0.6515, 0.5801, 0.5444,
     0.5176, 0.4819, 0.4462, 0.4284, 0.4016, 0.3748, 0.3391, 0.3124, 0.3034, 0.2856,
     0.2767, 0.2677, 0.2588, 0.2588, 0.2410, 0.2320, 0.2142, 0.2053, 0.1963, 0.1963,
     0.1874, 0.1874, 0.1785, 0.1785, 0.1696, 0.1606, 0.1517, 0.1517, 0.1517, 0.1428,
     0.1428, 0.1428, 0.1428, 0.1339, 0.1339, 0.1249, 0.1249, 0.1160, 0.1160, 0.1160,
     0.1160, 0.1160, 0.1071, 0.1071, 0.1071, 0.0982, 0.0982, 0.0982, 0.0982, 0.0982,
     0.0982, 0.0982, 0.0892, 0.0892, 0.0892, 0.0892, 0.0892, 0.0803, 0.0803, 0.0803,
     0.0803, 0.0803, 0.0803, 0.0803, 0.0803, 0.0803, 0.0714, 0.0714, 0.0714, 0.0714,
     0.0714, 0.0714, 0.0714, 0.0714, 0.0714, 0.0714, 0.0714, 0.0714, 0.0714, 0.0714,
     0.0714, 0.0714, 0.0714, 0.0714, 0.0714, 0.0714, 0.0714, 0.0714, 0.0714, 0.0714],
))


@dataclass(frozen=True)
class SMatrixParams:
    """Extraction settings; defaults are BRAIN's GUI defaults."""

    centre_freq: float = 5e6            # Hz
    fract_bandwidth: float = 1.0        # filter half-bandwidth = centre_freq * fract_bandwidth / 2
    aperture_els: int = 8
    el_width: float = 0.53e-3           # m
    directivity_correction: bool = True
    propagation_correction: bool = True
    brain_compat: bool = True
    method: str = "orig"                # registry key in _METHODS


@dataclass(frozen=True)
class SMatrix:
    m: np.ndarray                       # (n_sub, n_sub) complex
    phi: np.ndarray                     # (n_sub,) rad, from +z toward +x
    focal_point: tuple[float, float]    # (x, z) m
    sub_centres: np.ndarray             # (n_sub,) x of the centres used for phi
    wavelength: float                   # c / centre_freq
    params: SMatrixParams
    q: np.ndarray                       # (n_el, n_el) corrected focal samples
    meta: dict = field(default_factory=dict)


@dataclass(frozen=True)
class SizingResult:
    dphi: float                         # HWHM of |diag S| [rad]; nan if failed
    peak_angle: float                   # rad
    length_over_lambda: float           # nan if failed
    length: float                       # m; nan if failed
    status: str                         # ok | one_sided_low | one_sided_high | peak_at_edge, +_clamped

    def summary(self) -> str:
        if not np.isfinite(self.length):
            return f"sizing failed ({self.status})"
        return (f"peak {np.degrees(self.peak_angle):.1f} deg, HWHM {np.degrees(self.dphi):.1f} deg, "
                f"length {self.length * 1e3:.2f} mm ({self.length_over_lambda:g} lambda) [{self.status}]")


# --------------------------------------------------------------------------- filtering


def brain_filter(n: int, dt: float, centre_freq: float, half_bandwidth: float,
                 db_down: float = 40.0, force_zero: bool = True) -> np.ndarray:
    """BRAIN ``fn_calc_filter``: one-sided Gaussian over FFT bins, ``db_down`` dB down at the half-bandwidth.

    The frequency of bin k is ``k / (n - 1) * fs`` (MATLAB ``linspace(0, 1, n)``), not ``k / n * fs``.
    """
    max_freq = 1.0 / dt
    fract = 10.0 ** (-db_down / 20.0)
    r = np.linspace(0.0, 1.0, n) - centre_freq / max_freq
    r1 = (half_bandwidth / max_freq) / np.sqrt(-np.log(fract))
    window = np.exp(-((r / r1) ** 2))
    if force_zero:
        window[window < fract] = 0.0
    return window


def apply_brain_filter(data: np.ndarray, time: np.ndarray, centre_freq: float, fract_bandwidth: float) -> np.ndarray:
    """Filter along the last axis exactly as the S-matrix routine does; returns complex traces."""
    filt = brain_filter(time.size, float(time[1] - time[0]), centre_freq, centre_freq * fract_bandwidth / 2)
    return np.fft.ifft(np.fft.fft(np.asarray(data), axis=-1) * filt, axis=-1)


# --------------------------------------------------------------------------- core


def subaperture_matrix(n_el: int, n_ap: int, *, brain_compat: bool = True):
    """0/1 matrix ``a`` (n_el, n_sub) of sliding ``n_ap``-element windows, and the element indices
    ``(lo, hi)`` whose mid-point is each window's angular centre (see module docstring)."""
    if not 1 <= n_ap < n_el:
        raise ValueError(f"aperture_els must be in [1, {n_el - 1}]; got {n_ap}.")
    n_sub = n_el - n_ap if brain_compat else n_el - n_ap + 1
    start = np.arange(n_sub)
    rows = np.arange(n_el)[:, None]
    a = ((rows >= start) & (rows < start + n_ap)).astype(float)
    return a, start, start + (n_ap if brain_compat else n_ap - 1)


def _orig_method(tx, rx, traces, time, elements, focal_point, c, p: SMatrixParams):
    n = elements.shape[0]
    x, z = focal_point
    xe, ze = elements[:, 0], elements[:, 1]
    traces = apply_brain_filter(traces, time, p.centre_freq, p.fract_bandwidth)

    d1 = np.hypot(xe - x, ze - z)
    d2 = d1[tx] + d1[rx]
    tc = time * c                                   # BRAIN interpolates on the distance axis
    hi = np.clip(np.searchsorted(tc, d2, side="right"), 1, tc.size - 1)
    lo = hi - 1
    w = (d2 - tc[lo]) / (tc[hi] - tc[lo])
    k = np.arange(tx.size)
    vals = traces[k, lo] * (1.0 - w) + traces[k, hi] * w
    vals[(d2 < tc[0]) | (d2 > tc[-1])] = 0.0

    q = np.zeros((n, n), dtype=complex)
    q[tx, rx] = vals
    if not np.any(np.tril(q, -1)):                  # half-matrix capture: mirror by reciprocity
        q = q + np.triu(q, 1).T
    return smatrix_from_focal_samples(q, elements, focal_point, c, p)


def smatrix_from_focal_samples(q, elements, focal_point, c, p: SMatrixParams):
    """Steps 3-4 of the "orig" method on a full ``(n, n)`` matrix of filtered focal samples:
    corrections, then ``S = a^T q a``. Returns ``(S, phi, centres, q_corrected)``."""
    q = np.array(q, dtype=complex)
    xe, ze = elements[:, 0], elements[:, 1]
    x, z = focal_point
    d1 = np.hypot(xe - x, ze - z)
    if p.propagation_correction:
        q = q * np.sqrt(d1)[:, None] * np.sqrt(d1)[None, :]
    if p.directivity_correction:
        theta = np.arctan2(xe - x, ze - z)
        lam = c / p.centre_freq
        g = np.cos(theta) * np.sinc(p.el_width * np.sin(theta) / lam)
        q = q / g[:, None] / g[None, :]
    a, i_lo, i_hi = subaperture_matrix(elements.shape[0], p.aperture_els, brain_compat=p.brain_compat)
    centres = (xe[i_lo] + xe[i_hi]) / 2
    phi = np.arctan2(x - centres, z)
    return a.T @ q @ a, phi, centres, q


_METHODS = {"orig": _orig_method}


def extract_smatrix(fmc, time, elements, focal_point, wave_speed, params: SMatrixParams = SMatrixParams(),
                    *, pairs=None) -> SMatrix:
    """S-matrix at ``focal_point`` from a full ``(n, n, nt)`` cube, or ``(n_pairs, nt)`` with 0-based ``pairs``."""
    fmc = np.asarray(fmc)
    time = np.asarray(time, dtype=float)
    elements = np.asarray(elements, dtype=float)
    n = elements.shape[0]
    if elements.shape != (n, 2):
        raise ValueError("elements must have shape (n_el, 2) as (x, z).")
    if pairs is None:
        if fmc.shape[:2] != (n, n) or fmc.ndim != 3:
            raise ValueError(f"fmc must be ({n}, {n}, nt) when pairs is not given; got {fmc.shape}.")
        tx, rx = (g.ravel() for g in np.meshgrid(np.arange(n), np.arange(n), indexing="ij"))
        traces = fmc.reshape(n * n, -1)
    else:
        pairs = np.asarray(pairs, dtype=int)
        if fmc.ndim != 2 or fmc.shape[0] != pairs.shape[0]:
            raise ValueError("pair-ordered fmc must be (n_pairs, nt) matching pairs.")
        tx, rx, traces = pairs[:, 0], pairs[:, 1], fmc
    if traces.shape[-1] != time.size:
        raise ValueError(f"{traces.shape[-1]} samples per trace but {time.size} time points.")
    if params.method not in _METHODS:
        raise ValueError(f"unknown S-matrix method {params.method!r}; available: {sorted(_METHODS)}")
    c = float(wave_speed)
    fp = (float(focal_point[0]), float(focal_point[1]))
    m, phi, centres, q = _METHODS[params.method](tx, rx, traces, time, elements, fp, c, params)
    return SMatrix(m=m, phi=phi, focal_point=fp, sub_centres=centres, wavelength=c / params.centre_freq,
                   params=params, q=q, meta={"wave_speed": c, "n_elements": n})


def find_focal_point(cube, time, elements, wave_speed, box_x, box_z, *, dx: float = 0.1e-3):
    """Argmax of the TFM envelope inside the box ``[x0, x1] x [z0, z1]`` (BRAIN's selection step).

    Returns ``((x, z), image, x_grid, z_grid)``.
    """
    xg = np.arange(min(box_x), max(box_x) + dx / 2, dx)
    zg = np.arange(min(box_z), max(box_z) + dx / 2, dx)
    img = tfm_image(cube, time, elements, xg, zg, wave_speed, pixel_chunk_size=256)
    iz, ix = np.unravel_index(int(np.argmax(img)), img.shape)
    return (float(xg[ix]), float(zg[iz])), img, xg, zg


# --------------------------------------------------------------------------- sizing


def hwhm_from_smatrix(s: SMatrix) -> tuple[float, int, str]:
    """BRAIN's half-width at half-maximum of ``|diag S|`` in angle: ``(dphi, peak_index, status)``."""
    di = np.abs(np.diag(s.m))
    i2 = int(np.argmax(di))
    above = np.flatnonzero(di > di[i2] / 2)
    i1, i3, last = int(above.min()), int(above.max()), di.size - 1
    if i2 in (0, last):
        return float("nan"), i2, "peak_at_edge"
    if i1 > 0 and i3 < last:
        return abs(s.phi[i3] - s.phi[i1]) / 2, i2, "ok"
    dphi, status = float("nan"), ""
    if i1 == 0:
        dphi, status = abs(s.phi[i3] - s.phi[i2]), "one_sided_low"
    if i3 == last:                                  # BRAIN: overrides the case above when both apply
        dphi, status = abs(s.phi[i2] - s.phi[i1]), "one_sided_high"
    return float(dphi), i2, status


def crack_length_from_hwhm(dphi: float, *, brain_compat: bool = True) -> tuple[float, bool]:
    """Crack length / wavelength from the HWHM [rad] by BRAIN's step lookup; ``(ratio, clamped)``."""
    length, hw = BRAIN_HWHM_TABLE[:, 0], BRAIN_HWHM_TABLE[:, 1]
    if dphi < hw.min():
        return float(length.min() if brain_compat else length.max()), True
    if dphi > hw.max():
        return float(length.max() if brain_compat else length.min()), True
    return float(length[np.flatnonzero(hw > dphi).max()]), False


def size_from_smatrix(s: SMatrix) -> SizingResult:
    dphi, i2, status = hwhm_from_smatrix(s)
    if not np.isfinite(dphi):
        return SizingResult(dphi, float(s.phi[i2]), float("nan"), float("nan"), status)
    ratio, clamped = crack_length_from_hwhm(dphi, brain_compat=s.params.brain_compat)
    return SizingResult(dphi, float(s.phi[i2]), ratio, ratio * s.wavelength, status + ("_clamped" if clamped else ""))
