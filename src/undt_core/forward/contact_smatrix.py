"""Contact-array FMC from a scattering matrix in a 2D isotropic half-space (hybrid "Model B").

For transmitter i and receiver j on the free surface z = 0 and a flaw with L-L scattering
matrix S centred at ``x_c`` (``exp(-i omega t)`` convention):

    F_ij(omega) = P(omega) K0 D(theta_i) D(theta_j) s_i s_j lambda / sqrt(r_i r_j)
                  exp(i k (r_i + r_j)) S(theta_i, theta_j, omega),
    K0 = -i kappa^2 exp(-i pi/4) / (pi mu),   kappa = c_L / c_S,

with ``r``, ``theta`` the element-to-flaw distance and ray angle (from +z towards +x),
``P`` the total force per unit length applied by the transmitter, and ``F`` the
face-averaged normal displacement (positive into the solid) at the receiver. It is Nowers
et al. (2016) Eq. (15) for a homogeneous isotropic half-space with absolute amplitudes:

* Transmission. A uniform normal traction of total force P on a strip of width w radiates the
  L far field ``u_r = P T``, ``T = i D(theta) s(theta) sqrt(lambda/r) exp(i (k r - pi/4)) / (2 pi mu)``
  (Miller and Pursey 1954 in 2D, by stationary phase), with the Miller-Pursey directivity
  ``D = cos t (kappa^2 - 2 sin^2 t) / F0(t)``,
  ``F0 = (kappa^2 - 2 sin^2 t)^2 + 4 sin^2 t cos t sqrt(kappa^2 - sin^2 t)``,
  and the strip factor ``s = sinc(k w sin(t) / 2)`` (``np.sinc(w sin(t) f / c_L)``).
* Reception. An incoming L plane wave of amplitude A (along its propagation direction)
  produces a face-averaged normal displacement ``-2 kappa^2 D(theta) s(theta) A``, which follows
  from T by reciprocity and equals the free-surface reflection solution.
* Scattering. Incident field at the flaw ``u = P T d exp(i k d.(x - x_c))``, scattered far field
  ``P T S sqrt(lambda/r) exp(i k r)`` (see ``undt_core.scattering.fe_farfield.SMatrixTable``).

Neglected: the plate's back wall and any other boundary, multiple flaw-surface
interactions, S-wave modes (LS, SL, SS), and the curvature of the incident wavefront over
the flaw (plane-wave incidence at the flaw centre).

``table`` may be the element-angle :class:`~undt_core.scattering.fe_farfield.SMatrixTable` or a
full-circle table placed in the specimen with :class:`PlacedSMatrix` (any position and
orientation; ``docs/model_b_smatrix_fmc.md``, "Synthesis from a full-circle table").
"""
from __future__ import annotations

import numpy as np

from ..scattering.smatrix360 import wrap_angle


def halfspace_l_directivity(theta, c_l: float, c_s: float) -> np.ndarray:
    """Miller-Pursey L-wave directivity ``D(theta)`` of a normal line load on a half-space (D(0) = c_S^2/c_L^2)."""
    k2 = (c_l / c_s) ** 2
    s2 = np.sin(np.asarray(theta, float)) ** 2
    c = np.cos(np.asarray(theta, float))
    a = k2 - 2 * s2
    return c * a / (a ** 2 + 4 * s2 * c * np.sqrt(k2 - s2))


def strip_factor(theta, freqs, width: float, c_l: float) -> np.ndarray:
    """``sinc(k w sin(theta) / 2)``; ``theta`` (...,) and ``freqs`` (nf,) broadcast to (..., nf)."""
    return np.sinc(width * np.sin(np.asarray(theta, float))[..., None] * np.asarray(freqs, float) / c_l)


def contact_l_transmit(theta, r, freqs, c_l, c_s, rho, width) -> np.ndarray:
    """Radial L displacement per unit total force, ``T`` (..., nf), ``exp(-i omega t)`` convention."""
    theta, r = np.asarray(theta, float), np.asarray(r, float)
    freqs = np.asarray(freqs, float)
    mu = rho * c_s ** 2
    lam = c_l / freqs
    k = 2 * np.pi * freqs / c_l
    D = halfspace_l_directivity(theta, c_l, c_s)[..., None]
    return (1j * D * strip_factor(theta, freqs, width, c_l) * np.sqrt(lam / r[..., None])
            * np.exp(1j * (k * r[..., None] - np.pi / 4)) / (2 * np.pi * mu))


def contact_l_receive(theta, freqs, c_l, c_s, width) -> np.ndarray:
    """Face-averaged normal displacement per unit incoming L plane-wave amplitude (..., nf)."""
    D = halfspace_l_directivity(theta, c_l, c_s)[..., None]
    return -2 * (c_l / c_s) ** 2 * D * strip_factor(theta, freqs, width, c_l)


def element_rays(elements_xz, centre_xz):
    """Distance and ray angle (from +z towards +x) from each surface element to ``centre_xz``."""
    e = np.asarray(elements_xz, float)
    d = np.asarray(centre_xz, float) - e
    return np.hypot(d[:, 0], d[:, 1]), np.arctan2(d[:, 0], d[:, 1])


def contact_propagation_factor(tx_xz, rx_xz, centre_xz, freqs, *, c_l, c_s, rho, width, wavenumber=None):
    """Everything in ``F_ij / (P S)``: ``K0 D_i D_j s_i s_j lambda / sqrt(r_i r_j) exp(i (k_i r_i + k_j r_j))``.

    Physics convention (``exp(-i omega t)``), shape ``(nf, n_tx, n_rx)``. ``wavenumber`` as in
    :func:`synthesize_contact_fmc`. Dividing a measured flaw-response spectrum ``F / P`` by this
    gives the calibrated S-matrix sample of each transmit-receive pair.
    """
    f = np.asarray(freqs, float)
    r_t, th_t = element_rays(tx_xz, centre_xz)
    r_r, th_r = element_rays(rx_xz, centre_xz)
    if wavenumber is None:
        k_t = k_r = np.broadcast_to(2 * np.pi * f / c_l, (1, f.size))
    else:
        k_t, k_r = wavenumber(f, th_t), wavenumber(f, th_r)
    mu = rho * c_s ** 2
    K0 = -1j * (c_l / c_s) ** 2 * np.exp(-1j * np.pi / 4) / (np.pi * mu)
    a_t = (halfspace_l_directivity(th_t, c_l, c_s)[:, None] * strip_factor(th_t, f, width, c_l)
           * np.exp(1j * r_t[:, None] * k_t) / np.sqrt(r_t)[:, None])          # (ntx, nf)
    a_r = (halfspace_l_directivity(th_r, c_l, c_s)[:, None] * strip_factor(th_r, f, width, c_l)
           * np.exp(1j * r_r[:, None] * k_r) / np.sqrt(r_r)[:, None])          # (nrx, nf)
    return K0 * (c_l / f)[:, None, None] * a_t.T[:, :, None] * a_r.T[:, None, :]


def ray_to_polar(theta) -> np.ndarray:
    """Polar angle (from +x towards +z) of the direction from the flaw to an element whose
    element-to-flaw ray is at ``theta`` (from +z towards +x): ``wrap(3 pi / 2 - theta)``.
    It is ``phi_in`` for a transmitter and ``phi_out`` for a receiver."""
    return wrap_angle(1.5 * np.pi - np.asarray(theta, float))


class PlacedSMatrix:
    """A full-circle :class:`~undt_core.scattering.smatrix360.SMatrix360` placed in the specimen.

    ``table`` is in the defect's own frame (major axis along +z); the defect is centred at
    ``centre_xz`` with its major axis at ``orientation_deg`` from +x towards +z (None: no rotation,
    e.g. a table already in the specimen frame or an orientation-free defect). It provides the
    ``freqs``, ``centre_xz`` and ``interpolate(theta_tx, theta_rx, freqs)`` used by
    :func:`synthesize_contact_fmc`:

        S(theta_t, theta_r, f) = S_mode(phi_in = p(theta_t) - rho, phi_out = p(theta_r) - rho, f),
        p(theta) = ray_to_polar(theta),  rho = psi - pi / 2,

    which equals querying ``table.rotated(rho)`` at ``(p(theta_t), p(theta_r))`` (no table copy).
    """

    def __init__(self, table, centre_xz, orientation_deg=None, mode: str = "LL"):
        self.table = table
        self.centre_xz = np.asarray(centre_xz, float)
        self.orientation_deg = orientation_deg
        self.rotation = 0.0 if orientation_deg is None else np.radians(float(orientation_deg)) - np.pi / 2
        self.mode = mode
        self.freqs = table.freqs

    def interpolate(self, theta_tx, theta_rx, freqs, method=None) -> np.ndarray:
        """``(nf, n_tx, n_rx)`` S at element ray angles (``method`` ignored: periodic cubic spline)."""
        p_t = ray_to_polar(theta_tx) - self.rotation
        p_r = ray_to_polar(theta_rx) - self.rotation
        return self.table.interpolate(self.mode, p_t[:, None], p_r[None, :], freqs=freqs)


def synthesize_contact_fmc(tx_xz, rx_xz, table, time, force, *, c_l, c_s, rho, width,
                           wavenumber=None, time_advance: float = 0.0, band=None,
                           method: str = "cubic", n_fft: int | None = None):
    """Time-domain FMC ``(n_tx, n_rx, nt)`` from an :class:`SMatrixTable`.

    Args:
        tx_xz, rx_xz: element centres on the surface z = 0, (n, 2).
        table: ``SMatrixTable`` or :class:`PlacedSMatrix` (``table.centre_xz`` is the flaw reference point).
        time: uniform time axis of ``force`` and of the output (s).
        force: transmitted total force history per unit length (N/m), (nt,).
        wavenumber: optional callable ``k(f, theta)`` returning (n_elements, nf) wavenumbers for
            the propagation phase along each element's ray (e.g. to match an FE model's
            direction-dependent numerical dispersion); default ``2 pi f / c_l``.
        time_advance: shift every trace earlier by this time (s); BristolFE's explicit
            scheme needs one time step (see Model B notes).
        band: (f_min, f_max) in Hz; the spectrum is zero outside it and outside the table.
        n_fft: FFT length (default ``2 nt``, so nothing wraps into the record).
    """
    tx_xz, rx_xz = np.asarray(tx_xz, float), np.asarray(rx_xz, float)
    time = np.asarray(time, float)
    nt = time.size
    dt = float(time[1] - time[0])
    n_fft = n_fft or 2 * nt
    freqs = np.fft.rfftfreq(n_fft, dt)
    use = (freqs >= table.freqs[0]) & (freqs <= table.freqs[-1]) & (freqs > 0)
    if band is not None:
        use &= (freqs >= band[0]) & (freqs <= band[1])
    f = freqs[use]
    P = np.fft.rfft(np.asarray(force, float), n_fft)[use] * np.exp(2j * np.pi * f * time_advance)  # NumPy convention
    _, th_t = element_rays(tx_xz, table.centre_xz)
    _, th_r = element_rays(rx_xz, table.centre_xz)
    H = contact_propagation_factor(tx_xz, rx_xz, table.centre_xz, f, c_l=c_l, c_s=c_s, rho=rho, width=width,
                                   wavenumber=wavenumber)
    H *= table.interpolate(th_t, th_r, f, method=method)                     # physics convention
    spec = np.zeros((tx_xz.shape[0], rx_xz.shape[0], freqs.size), complex)
    spec[:, :, use] = np.transpose(np.conj(H) * P[:, None, None], (1, 2, 0))
    return np.fft.irfft(spec, n_fft, axis=-1)[..., :nt]


def brain_filter_at(freqs, n_samples: int, dt: float, centre_freq: float, fract_bandwidth: float,
                    db_down: float = 40.0) -> np.ndarray:
    """BRAIN ``fn_calc_filter`` (as :func:`undt_core.imaging.smatrix.brain_filter`) evaluated at true
    frequencies ``freqs`` for an ``n_samples`` record: FFT bin k (true frequency k / (n dt)) carries the
    window value of the label k / ((n - 1) dt), i.e. the label is ``f n / (n - 1)``."""
    fs = 1.0 / dt
    fract = 10.0 ** (-db_down / 20.0)
    label = np.asarray(freqs, float) * n_samples / (n_samples - 1)
    r1 = (centre_freq * fract_bandwidth / 2 / fs) / np.sqrt(-np.log(fract))
    w = np.exp(-(((label - centre_freq) / fs) / r1) ** 2)
    w[w < fract] = 0.0
    return w


def focal_sample_operator(elements_xz, focal_xz, freqs, force, time, *, time_zero: float, wave_speed: float,
                          c_l, c_s, rho, width, centre_freq: float, fract_bandwidth: float,
                          time_advance: float = 0.0, wavenumber=None) -> np.ndarray:
    """Operator ``A[k, i, j]`` with which BRAIN's band-passed focal samples of a Model B FMC are

        q_ij = sum_k A[k, i, j] * conj(S(theta_i, theta_j, f_k)),

    for a flaw whose S-matrix reference point is ``focal_xz`` (the candidate defect is centred on the
    focal point). Frequency-domain form of :func:`synthesize_contact_fmc` followed by the sampling step of
    :func:`undt_core.imaging.smatrix.extract_smatrix` (filter, sample at the two-way time ``(d_i + d_j) /
    wave_speed`` after ``time_zero``); ``freqs`` must be uniformly spaced (Riemann sum). The corrections and
    sub-apertures are then :func:`undt_core.imaging.smatrix.smatrix_from_focal_samples`. Derivation:
    docs/model_b_smatrix_fmc.md, "Predicted S-matrix extraction".
    """
    el = np.asarray(elements_xz, float)
    f = np.asarray(freqs, float)
    time = np.asarray(time, float)
    dt = float(time[1] - time[0])
    df = float(f[1] - f[0]) if f.size > 1 else 1.0
    t_rel = time - time[0]
    p_hat = (np.exp(-2j * np.pi * f[:, None] * t_rel[None, :]) @ np.asarray(force, float)) * dt
    p_hat *= np.exp(2j * np.pi * f * time_advance)
    W = brain_filter_at(f, time.size, dt, centre_freq, fract_bandwidth)
    H = contact_propagation_factor(el, el, focal_xz, f, c_l=c_l, c_s=c_s, rho=rho, width=width, wavenumber=wavenumber)
    d = np.hypot(el[:, 0] - focal_xz[0], el[:, 1] - focal_xz[1])
    t_s = (d[:, None] + d[None, :]) / wave_speed + time_zero - time[0]
    return (df * W * p_hat)[:, None, None] * np.conj(H) * np.exp(2j * np.pi * f[:, None, None] * t_s[None])


def polar_to_ray_angle(phi) -> np.ndarray:
    """Propagation-direction angle from +x towards +z -> the element-ray convention (from +z towards +x)."""
    phi = np.asarray(phi, float)
    return np.arctan2(np.cos(phi), np.sin(phi))


def synthesize_ray_fmc(table, time, force, *, rays_tx: dict, rays_rx: dict, c_l, c_s, rho, width,
                       time_advance: float = 0.0, band=None, n_fft: int | None = None):
    """Time-domain FMC ``(n_tx, n_rx, nt)`` with propagation along traced rays (anisotropic Model B).

    Nowers et al. (2016) Eq. (15) in the absolute-amplitude form of :func:`synthesize_contact_fmc`:

        F_ij = P K0 (lambda / sqrt(L_i L_j)) D(theta_i) s_i D(theta_j) s_j exp(i omega (t_i + t_j))
               S(alpha_i, alpha_j),

    ``rays_*`` dicts per element (arrays of length n): ``time`` (element -> flaw travel time, s), ``length`` (ray
    path length, m; isotropic-style spreading as Nowers, no ray-tube or transmission loss), ``depart`` (ray
    direction leaving the element) and ``arrive`` (ray direction arriving at the flaw), both as element-ray
    angles from +z towards +x (:func:`polar_to_ray_angle`). ``lambda = c_L / f`` and the directivity are those of
    the isotropic parent at the element. ``table`` as in :func:`synthesize_contact_fmc` (e.g. PlacedSMatrix);
    S is looked up at the arrival angles (isotropic S-matrix inside the weld, Nowers). See
    docs/anisotropy_raytracing.md.
    """
    time = np.asarray(time, float)
    nt = time.size
    dt = float(time[1] - time[0])
    n_fft = n_fft or 2 * nt
    freqs = np.fft.rfftfreq(n_fft, dt)
    use = (freqs >= table.freqs[0]) & (freqs <= table.freqs[-1]) & (freqs > 0)
    if band is not None:
        use &= (freqs >= band[0]) & (freqs <= band[1])
    f = freqs[use]
    P = np.fft.rfft(np.asarray(force, float), n_fft)[use] * np.exp(2j * np.pi * f * time_advance)
    mu = rho * c_s ** 2
    K0 = -1j * (c_l / c_s) ** 2 * np.exp(-1j * np.pi / 4) / (np.pi * mu)

    def leg(r):
        th = np.asarray(r["depart"], float)
        return (halfspace_l_directivity(th, c_l, c_s)[:, None] * strip_factor(th, f, width, c_l)
                * np.exp(2j * np.pi * np.asarray(r["time"], float)[:, None] * f) / np.sqrt(np.asarray(r["length"], float))[:, None])
    H = K0 * (c_l / f)[:, None, None] * leg(rays_tx).T[:, :, None] * leg(rays_rx).T[:, None, :]
    H *= table.interpolate(np.asarray(rays_tx["arrive"], float), np.asarray(rays_rx["arrive"], float), f)
    spec = np.zeros((H.shape[1], H.shape[2], freqs.size), complex)
    spec[:, :, use] = np.transpose(np.conj(H) * P[:, None, None], (1, 2, 0))
    return np.fft.irfft(spec, n_fft, axis=-1)[..., :nt]
