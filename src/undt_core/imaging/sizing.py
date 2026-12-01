"""Image-based defect sizing: BRAIN's -6 dB rectangle method, FWHM along the defect axis, tip-to-tip.

* :func:`brain_6db_rectangle` ports Bristol BRAIN ``Analysis/fn_2d_sizing_wrapper.m`` (brain1 @ 439d359,
  "2D direct image sizing"): Fourier up-sampling of the selected region to >= ``min_image_pts`` per axis,
  threshold ``db_down`` below the region's maximum, and the rectangle around the above-threshold pixel
  centres that has the minimum area ("Minimise area") or the maximum long side ("Maximise length") over
  ``ang_pts`` rotations in [0, pi/2]. Length = long side; angle as BRAIN's ``fn_plot_result``.
* :func:`fwhm_along_axis` - full width at half the maximum amplitude (-6.02 dB) of the image profile
  along a line through the peak. Not a Bristol routine (none in brain1 or arim); the standard definition.
* :func:`tip_to_tip` - separation of the two strongest local maxima of the profile along the defect axis
  (tip-diffraction sizing on an image). Not a Bristol routine; definition in docs/sizing.md.

Images are linear amplitudes ``img[iz, ix]`` on regular grids ``x``, ``z`` (m). See ``docs/sizing.md``.
"""
from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.interpolate import RegularGridInterpolator


def _interpft(a: np.ndarray, n: int, axis: int) -> np.ndarray:
    """MATLAB ``interpft``: periodic Fourier interpolation to ``n`` samples along ``axis``."""
    return signal.resample(a, n, axis=axis)


def brain_6db_rectangle(img, x, z, box_x=None, box_z=None, *, db_down: float = 6.0, min_image_pts: int = 200,
                        ang_pts: int = 91, method: str = "min_area") -> dict:
    """BRAIN "2D direct image sizing" on the region ``box_x`` x ``box_z`` (default: whole image).

    Returns ``length`` (m), ``width`` (m, the other side), ``angle`` (rad, BRAIN's: angle of the long side
    measured as in ``fn_plot_result``), ``centre`` (x, z), ``corners`` (5 x 2, closed), ``n_pixels``.
    """
    x, z = np.asarray(x, float), np.asarray(z, float)
    img = np.abs(np.asarray(img))
    bx = (x.min(), x.max()) if box_x is None else box_x
    bz = (z.min(), z.max()) if box_z is None else box_z
    i1 = np.flatnonzero((x >= min(bx)) & (x <= max(bx)))
    i2 = np.flatnonzero((z >= min(bz)) & (z <= max(bz)))
    xr, zr = x[i1], z[i2]
    fr = img[np.ix_(i2, i1)]
    if i1.size < min_image_pts:
        fr = _interpft(fr, min_image_pts, axis=1)
        xr = np.arange(min_image_pts) * (xr[1] - xr[0]) * i1.size / min_image_pts + xr[0]
    if i2.size < min_image_pts:
        fr = _interpft(fr, min_image_pts, axis=0)
        zr = np.arange(min_image_pts) * (zr[1] - zr[0]) * i2.size / min_image_pts + zr[0]
    fr = np.abs(fr)
    b = fr >= fr.max() * 10 ** (-db_down / 20)
    j2, j1 = np.nonzero(b)
    px, pz = xr[j1], zr[j2]
    t, r = np.arctan2(pz, px), np.hypot(px, pz)                        # cart2pol about the coordinate origin
    best = None
    for a in np.linspace(0.0, np.pi / 2, ang_pts):
        xrot, zrot = r * np.cos(t - a), r * np.sin(t - a)
        x0, x1, z0, z1 = xrot.min(), xrot.max(), zrot.min(), zrot.max()
        area = (x1 - x0) * (z1 - z0)
        ln = max(x1 - x0, z1 - z0)
        key = area if method == "min_area" else -ln
        if best is None or key < best[0]:                             # strict: first angle wins ties (BRAIN)
            tr = np.arctan2([z0, z0, z1, z1, z0], [x0, x1, x1, x0, x0])
            rr = np.hypot([x0, x1, x1, x0, x0], [z0, z0, z1, z1, z0])
            best = (key, np.column_stack([rr * np.cos(tr + a), rr * np.sin(tr + a)]))
    if method not in ("min_area", "max_length"):
        raise ValueError("method must be 'min_area' or 'max_length'")
    c = best[1]
    d1, d2 = np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[2] - c[1])
    a1 = np.arctan2(c[1, 1] - c[0, 1], c[1, 0] - c[0, 0])
    length, width, angle = (d1, d2, a1) if d1 > d2 else (d2, d1, a1 - np.pi / 2)
    return {"length": float(length), "width": float(width), "angle": float(angle),
            "centre": (float(c[:4, 0].mean()), float(c[:4, 1].mean())), "corners": c, "n_pixels": int(b.sum()),
            "method": method, "db_down": db_down}


def axis_angle_to_unit(angle: float) -> np.ndarray:
    """Unit vector (x, z) of an axis at ``angle`` from +x towards +z."""
    return np.array([np.cos(angle), np.sin(angle)])


def image_profile(img, x, z, centre, direction, half_length: float, n: int = 2001):
    """Linear-interpolated profile ``(s, values)`` along ``centre + s * direction``, |s| <= half_length."""
    interp = RegularGridInterpolator((np.asarray(z, float), np.asarray(x, float)), np.abs(np.asarray(img)),
                                     bounds_error=False, fill_value=0.0)
    u = np.asarray(direction, float) / np.linalg.norm(direction)
    s = np.linspace(-half_length, half_length, n)
    pts = np.column_stack([centre[1] + s * u[1], centre[0] + s * u[0]])
    return s, interp(pts)


def fwhm_along_axis(img, x, z, centre, direction, *, half_length: float = 10e-3, level_db: float = -6.0206) -> float:
    """Width (m) of the connected region around ``s = 0`` where the profile along ``direction`` is above
    ``level_db`` re its value at the profile maximum; crossings linearly interpolated; nan if the region
    reaches the end of the profile. Default level: half the maximum amplitude."""
    s, p = image_profile(img, x, z, centre, direction, half_length)
    k = int(np.argmax(p))
    lev = p[k] * 10 ** (level_db / 20)
    lo = k
    while lo > 0 and p[lo - 1] >= lev:
        lo -= 1
    hi = k
    while hi < p.size - 1 and p[hi + 1] >= lev:
        hi += 1
    if lo == 0 or hi == p.size - 1:
        return float("nan")

    def cross(i, j):
        return s[i] + (s[j] - s[i]) * (p[i] - lev) / (p[i] - p[j])

    return float(cross(hi, hi + 1) - cross(lo, lo - 1))


def tip_to_tip(img, x, z, centre, direction, *, half_length: float = 10e-3, min_separation: float = 1e-3,
               min_level_db: float = -20.0) -> dict:
    """Two strongest local maxima of the profile along the axis, at least ``min_separation`` apart and above
    ``min_level_db`` re the strongest. Returns separation (m; nan if no second peak), the two positions and
    the second peak's level (dB re the first)."""
    s, p = image_profile(img, x, z, centre, direction, half_length)
    peaks, _ = signal.find_peaks(p)
    if peaks.size == 0:
        return {"separation": float("nan"), "s": [], "second_dB": float("nan")}
    order = peaks[np.argsort(p[peaks])[::-1]]
    first = order[0]
    for k in order[1:]:
        if abs(s[k] - s[first]) >= min_separation and 20 * np.log10(p[k] / p[first]) >= min_level_db:
            return {"separation": float(abs(s[k] - s[first])), "s": [float(s[first]), float(s[k])],
                    "second_dB": float(20 * np.log10(p[k] / p[first]))}
    return {"separation": float("nan"), "s": [float(s[first])], "second_dB": float("nan")}
