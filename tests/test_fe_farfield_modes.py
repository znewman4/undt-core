"""fe_farfield: shear (T) projection, analytical point-force far fields, and the dispersion-corrected kernel."""
import numpy as np
import scipy.sparse as sp

from undt_core.scattering.fe_farfield import (farfield_amplitude, farfield_l_amplitude, farfield_s_amplitude,
                                              fit_projection_dispersion, point_force_farfield,
                                              point_force_farfield_l, point_force_farfield_s, transverse_dirs)

RHO, CL, CS = 8000.0, 5800.0, 3150.0
FREQS = np.linspace(1e6, 3e6, 9)


def test_transverse_dirs_is_plus_90_degrees():
    s = np.array([[1.0, 0.0], [0.0, 1.0], [np.cos(0.3), np.sin(0.3)]])
    t = transverse_dirs(s)
    np.testing.assert_allclose(t[:2], [[0.0, 1.0], [-1.0, 0.0]])            # +x -> +z, +z -> -x
    np.testing.assert_allclose(np.sum(s * t, axis=1), 0, atol=1e-15)
    np.testing.assert_allclose(np.linalg.norm(t, axis=1), 1)


def test_point_force_l_and_t_parts_are_the_projections_of_the_green_tensor():
    s = np.array([[np.sin(0.4), np.cos(0.4)]])
    t = transverse_dirs(s)
    F = np.ones(FREQS.size)
    for e in ([1.0, 0.0], [0.0, 1.0]):
        aL = point_force_farfield_l(e, [0, 0], s, FREQS, F, CL, RHO)
        aT = point_force_farfield_s(e, [0, 0], s, FREQS, F, CS, RHO)
        np.testing.assert_allclose(aL, np.exp(1j * np.pi / 4) / (4 * np.pi * RHO * CL ** 2) * (s @ e)[:, None] * F)
        np.testing.assert_allclose(aT, np.exp(1j * np.pi / 4) / (4 * np.pi * RHO * CS ** 2) * (t @ e)[:, None] * F)
    # A force along t radiates no L and full T along s
    assert np.allclose(point_force_farfield_l(t[0], [0, 0], s, FREQS, F, CL, RHO), 0)


def _single_node_case(s, pol, c, eps_true, x_node=(3e-3, -4e-3)):
    """Recorded spectra at one node (both DoFs, identity commutator) whose projection with
    ``eps_true`` equals the analytical point-force amplitude exactly."""
    dof_xy = np.array([x_node, x_node])
    dof = np.array([1, 2])
    C = sp.identity(2, format="csr")
    ref = point_force_farfield([1.0, 0.0], [0.0, 0.0], s, pol, FREQS, np.ones(FREQS.size), c, RHO)[0]
    p_fe = np.array([pol[0, 0], -pol[0, 1]])
    s_fe = np.array([s[0, 0], -s[0, 1]])
    comp = -p_fe[dof - 1]
    scale = -np.exp(1j * np.pi / 4) / (4 * np.pi * RHO * c ** 2)
    k = 2 * np.pi * FREQS / c * (1 + eps_true * (FREQS / 2e6) ** 2)
    v = comp[:, None] * (ref * np.exp(1j * k * (s_fe @ np.asarray(x_node))) / (scale * comp @ comp))[None, :]
    return C, dof_xy, dof, v, ref


def test_eps_none_equals_zero_and_wrappers_match():
    s = np.array([[np.sin(1.0), np.cos(1.0)]])
    C, xy, dof, v, _ = _single_node_case(s, s, CL, 0.0)
    a0 = farfield_amplitude(C, xy, dof, v, FREQS, s, s, CL, RHO)
    np.testing.assert_allclose(farfield_amplitude(C, xy, dof, v, FREQS, s, s, CL, RHO, eps=0.0), a0)
    np.testing.assert_allclose(farfield_l_amplitude(C, xy, dof, v, FREQS, s, CL, RHO), a0)
    t = transverse_dirs(s)
    np.testing.assert_allclose(farfield_s_amplitude(C, xy, dof, v, FREQS, s, CS, RHO),
                               farfield_amplitude(C, xy, dof, v, FREQS, s, t, CS, RHO))


def test_projection_with_true_eps_reproduces_reference_and_fit_recovers_it():
    for mode, c in (("L", CL), ("T", CS)):
        s = np.array([[np.sin(0.7), np.cos(0.7)]])
        pol = s if mode == "L" else transverse_dirs(s)
        eps_true = 0.0123
        C, xy, dof, v, ref = _single_node_case(s, pol, c, eps_true)
        a = farfield_amplitude(C, xy, dof, v, FREQS, s, pol, c, RHO, eps=eps_true)[0]
        np.testing.assert_allclose(a, ref, rtol=1e-10)
        if abs(pol[0, 0]) < abs(pol[0, 1]):          # the fit uses the force with the larger projection
            continue
        eps = fit_projection_dispersion(C, xy, dof, {"x": v, "z": v}, [0.0, 0.0], np.ones(FREQS.size), FREQS,
                                        s, pol, c, RHO)
        assert abs(eps[0] - eps_true) < 1e-5, (mode, eps)
