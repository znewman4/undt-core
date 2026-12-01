"""Tests for the hybrid contact-array / S-matrix model and the FE far-field helpers."""
import numpy as np
import pytest

from undt_core.array import strip_node_weights
from undt_core.forward.contact_smatrix import (contact_l_receive, contact_l_transmit, contact_propagation_factor,
                                               element_rays, halfspace_l_directivity, synthesize_contact_fmc)
from undt_core.scattering.fe_farfield import (SMatrixTable, hann_toneburst, hann_toneburst_spectrum, physics_dft,
                                              point_force_farfield_l)

CL, CS, RHO = 5800.0, 3150.0, 8000.0


def _free_surface_uz(theta):
    """Total normal displacement (+z into the solid) at a free surface z = 0 for an incoming L
    plane wave of unit amplitude arriving from angle theta (from +z), by solving the boundary
    conditions directly."""
    mu = RHO * CS ** 2
    lam = RHO * CL ** 2 - 2 * mu

    def trac(d, p, k):
        return (1j * k * (lam * np.dot(d, p) * np.eye(2) + mu * (np.outer(d, p) + np.outer(p, d))))[:, 1]

    kl, ks = 1 / CL, 1 / CS
    di = np.array([-np.sin(theta), -np.cos(theta)])
    dr = np.array([-np.sin(theta), np.cos(theta)])
    ph = np.arcsin(np.sin(theta) * CS / CL)
    ds, ps = np.array([-np.sin(ph), np.cos(ph)]), np.array([np.cos(ph), np.sin(ph)])
    R = np.linalg.solve(np.column_stack([trac(dr, dr, kl), trac(ds, ps, ks)]), -trac(di, di, kl))
    return (di[1] + R[0] * dr[1] + R[1] * ps[1]).real


@pytest.mark.parametrize("deg", [0, 15, 30, 45, 60, 75])
def test_receive_factor_matches_free_surface_reflection(deg):
    th = np.radians(deg)
    rec = contact_l_receive(np.array([th]), np.array([1e3]), CL, CS, 1e-9)[0, 0]
    assert rec == pytest.approx(_free_surface_uz(th), rel=1e-9)


def test_directivity_normal_incidence_and_transmit_amplitude():
    assert halfspace_l_directivity(0.0, CL, CS) == pytest.approx((CS / CL) ** 2)
    # Normal incidence: twice the full-space line-force far field |F| / (4 rho cL^2) sqrt(2 / (pi k r)).
    f, r = 2e6, 0.05
    T = contact_l_transmit(np.array([0.0]), np.array([r]), np.array([f]), CL, CS, RHO, 1e-9)[0, 0]
    k = 2 * np.pi * f / CL
    assert abs(T) == pytest.approx(2 / (4 * RHO * CL ** 2) * np.sqrt(2 / (np.pi * k * r)), rel=1e-9)


def _toy_table(centre):
    th = np.radians(np.arange(-80.0, 80.1, 2.0))
    freqs = np.linspace(0.5e6, 3.5e6, 61)
    s = np.ones((freqs.size, th.size, th.size), complex)          # isotropic point scatterer
    return SMatrixTable(freqs=freqs, angles=th, s=s, centre_xz=np.asarray(centre, float), c_l=CL)


def test_synthesised_fmc_is_reciprocal_and_arrives_on_time():
    centre = np.array([5e-3, 25e-3])
    el = np.column_stack([np.linspace(-20e-3, 10e-3, 6), np.zeros(6)])
    dt = 5e-9
    t = np.arange(0, 40e-6, dt)
    f0, nc = 2e6, 5
    force = hann_toneburst(t - nc / (2 * f0), f0, nc)
    F = synthesize_contact_fmc(el, el, _toy_table(centre), t, force, c_l=CL, c_s=CS, rho=RHO, width=0.7e-3,
                               band=(0.5e6, 3.5e6))
    assert np.allclose(F, np.swapaxes(F, 0, 1), atol=1e-9 * np.abs(F).max())
    r, _ = element_rays(el, centre)
    from scipy.signal import hilbert
    env = np.abs(hilbert(F, axis=-1))
    for i, j in [(0, 0), (1, 4), (5, 2)]:
        t_pred = (r[i] + r[j]) / CL + nc / (2 * f0)
        assert abs(t[np.argmax(env[i, j])] - t_pred) < 0.1e-6       # 2D spreading skews the envelope slightly


def test_propagation_factor_consistent_with_transmit_receive():
    centre = np.array([0.0, 30e-3])
    el = np.array([[-10e-3, 0.0], [5e-3, 0.0]])
    f = np.array([1.5e6, 2e6])
    H = contact_propagation_factor(el, el, centre, f, c_l=CL, c_s=CS, rho=RHO, width=0.7e-3)
    r, th = element_rays(el, centre)
    T = contact_l_transmit(th, r, f, CL, CS, RHO, 0.7e-3)              # (n, nf)
    R = contact_l_receive(th, f, CL, CS, 0.7e-3)
    lam = CL / f
    expected = T[0] * np.sqrt(lam / r[1]) * np.exp(1j * 2 * np.pi * f / CL * r[1]) * R[1]
    assert np.allclose(H[:, 0, 1], expected)


def test_table_interpolation_and_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    th = np.radians(np.arange(-60.0, 60.1, 5.0))
    freqs = np.array([1e6, 2e6, 3e6])
    s = rng.normal(size=(3, th.size, th.size)) + 1j * rng.normal(size=(3, th.size, th.size))
    tab = SMatrixTable(freqs=freqs, angles=th, s=s, centre_xz=np.array([1.0, 2.0]), c_l=CL, meta={"a": 1})
    pick = th[[3, 7, 1]]
    out = tab.interpolate(pick, pick[::-1], freqs=np.array([2e6, 2.5e6, 5e6]))
    assert np.allclose(out[0], s[1][np.ix_([3, 7, 1], [1, 7, 3])], atol=1e-6)
    assert np.allclose(out[1], 0.5 * (s[1] + s[2])[np.ix_([3, 7, 1], [1, 7, 3])], atol=1e-6)
    assert np.all(out[2] == 0)
    with pytest.raises(ValueError):
        tab.interpolate([np.radians(70)], [0.0])
    tab.save(tmp_path / "t.h5")
    back = SMatrixTable.load(tmp_path / "t.h5")
    assert np.allclose(back.s, s, atol=1e-5) and back.meta == {"a": 1}


def test_physics_dft_and_toneburst_spectrum():
    dt = 2e-9
    t = np.arange(0, 10e-6, dt)
    x = hann_toneburst(t - 3e-6, 2e6, 3)
    f = np.array([1.5e6, 2e6, 2.5e6])
    assert np.allclose(physics_dft(x, t, f), hann_toneburst_spectrum(f, 2e6, 3, 3e-6), rtol=1e-4, atol=1e-12)


def test_point_force_farfield_reciprocal_symmetry():
    dirs = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    A = point_force_farfield_l([1, 0], [0, 0], dirs, np.array([2e6]), np.array([1.0]), CL, RHO)
    assert abs(A[1, 0]) < 1e-20 and np.isclose(A[0, 0], -A[2, 0])


def test_strip_node_weights_partition():
    x = np.arange(0, 20e-3, 0.1e-3)
    W = strip_node_weights(x, [5e-3, 5.03e-3, 12.345e-3], 0.7e-3)
    assert np.allclose(W.sum(1), 1)
    assert np.allclose(W @ x, [5e-3, 5.03e-3, 12.345e-3], atol=1e-9)
