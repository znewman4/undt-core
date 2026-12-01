import numpy as np
import pytest

from undt_core.anisotropy.christoffel import (RayVelocity, TIStiffness, christoffel_velocities, group_velocity,
                                              phase_velocity)

W308 = TIStiffness(c11=263e9, c13=145e9, c33=216e9, c44=129e9, rho=8000.0, c12=98e9, c66=82.5e9)


@pytest.mark.parametrize("psi_deg", [0, 15, 30, 45, 60, 75, 90, 120, 200])
def test_closed_form_equals_full_christoffel(psi_deg):
    psi = np.radians(psi_deg)
    n = np.array([np.sin(psi), 0.0, np.cos(psi)])          # symmetry axis along z (Voigt 3)
    v = christoffel_velocities(W308.voigt(), n, W308.rho)  # descending: qP, then the shears
    assert np.isclose(phase_velocity(psi, W308, "qP"), v[0], rtol=1e-12)
    assert np.isclose(phase_velocity(psi, W308, "qSV"), v[1:], rtol=1e-12).any()


def test_isotropic_limit():
    lam, mu, rho = 100e9, 80e9, 8000.0
    iso = TIStiffness(c11=lam + 2 * mu, c13=lam, c33=lam + 2 * mu, c44=mu, rho=rho)
    psi = np.linspace(0, np.pi, 7)
    assert np.allclose(phase_velocity(psi, iso, "qP"), np.sqrt((lam + 2 * mu) / rho))
    assert np.allclose(phase_velocity(psi, iso, "qSV"), np.sqrt(mu / rho))
    vg, ang = group_velocity(psi, iso)
    assert np.allclose(vg, np.sqrt((lam + 2 * mu) / rho)) and np.allclose(ang, psi)


def test_group_velocity_properties():
    psi = np.linspace(-np.pi, np.pi, 721)
    v = phase_velocity(psi, W308)
    vg, ang = group_velocity(psi, W308)
    assert np.all(vg >= v - 1e-9)                          # |v_g| >= v
    assert np.allclose(vg * np.cos(ang - psi), v, rtol=1e-8)   # projection of v_g on the normal is v
    for a in (0.0, np.pi / 2):                             # symmetry directions: group = phase
        assert np.isclose(group_velocity(a, W308)[1], a, atol=1e-9)


def test_ray_velocity_group_inversion():
    rv = RayVelocity(W308, "group")
    psi = np.linspace(-3, 3, 50)
    vg, ang = group_velocity(psi, W308)
    axis = 0.4
    assert np.allclose(rv(ang + axis, axis), vg, rtol=1e-6)
    ph = RayVelocity(W308, "phase")
    assert np.allclose(ph(psi + axis, axis), phase_velocity(psi, W308))
