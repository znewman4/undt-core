"""fe_smatrix360: angle bookkeeping between FE runs and the SMatrix360 grid."""
import numpy as np
import pytest

from undt_core.scattering.fe_smatrix360 import incident_phi_in, mode_polarisation, polar_dirs
from undt_core.scattering.smatrix360 import make_angles


def test_incident_phi_in_is_the_direction_the_wave_comes_from():
    # propagating +z (down) comes from -z: polar -pi/2; propagating +x comes from -x: polar -pi (= pi)
    np.testing.assert_allclose(incident_phi_in(np.radians([0.0, 90.0, 180.0, 270.0])),
                               [-np.pi / 2, -np.pi, np.pi / 2, 0.0], atol=1e-12)
    th = np.radians(np.arange(0, 360, 2.0))
    d = np.column_stack([np.sin(th), np.cos(th)])
    np.testing.assert_allclose(polar_dirs(incident_phi_in(th)), -d, atol=1e-12)


def test_full_circle_runs_fill_the_grid_once():
    grid = make_angles(180)
    phi = incident_phi_in(np.radians(np.arange(0, 360, 2.0)))
    idx = np.rint((phi - grid[0]) / (2 * np.pi / 180)).astype(int) % 180
    assert np.unique(idx).size == 180


@pytest.mark.parametrize("mode", ["L", "T"])
def test_mode_polarisation(mode):
    d = polar_dirs(np.linspace(-np.pi, np.pi, 7, endpoint=False))
    p = mode_polarisation(mode, d)
    dot = np.sum(p * d, axis=1)
    np.testing.assert_allclose(dot, 1.0 if mode == "L" else 0.0, atol=1e-12)
