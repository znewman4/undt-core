import numpy as np
from scipy.optimize import minimize_scalar

from undt_core.anisotropy.christoffel import RayVelocity, TIStiffness, group_velocity
from undt_core.anisotropy.raytrace import RayNetwork, ray_quantities
from undt_core.anisotropy.weld_map import CellMap, ogilvy_orientation

W308 = TIStiffness(c11=263e9, c13=145e9, c33=216e9, c44=129e9, rho=8000.0)
SRC = np.array([[0.0, 0.0]])
TGT = np.array([[x, z] for x, z in ((0.0, 25e-3), (15e-3, 20e-3), (25e-3, 10e-3), (-20e-3, 22e-3))])
BOX = ((-30e-3, 30e-3), (0.0, 30e-3))


def _net(orientation=None, kind="phase", seed=1):
    fixed = np.vstack([SRC, TGT])
    return RayNetwork.build(fixed, *BOX, orientation=orientation, ti_velocity=RayVelocity(W308, kind), seed=seed)


def test_isotropic_times_within_network_noise():
    net = _net()
    q = ray_quantities(net, [0], list(range(1, 5)))
    exact = np.hypot(*(TGT - SRC).T) / 5800.0
    err = q["time"][0] - exact
    assert np.all(err >= -1e-12)                     # a graph path is never shorter than the straight line
    assert np.all(err < 0.05e-6)                     # Nowers 2014 accuracy target, +-0.05 us
    ang = np.degrees(q["end_angle"][0])
    assert np.allclose(ang, np.degrees(np.arctan2(*(TGT - SRC).T[::-1])), atol=6)


def test_homogeneous_ti_group_edges_give_group_times():
    axis = np.radians(60.0)
    orient = lambda x, z: np.full(np.shape(x), axis)          # noqa: E731
    d = TGT - SRC
    th = np.arctan2(d[:, 1], d[:, 0])
    exact = np.hypot(d[:, 0], d[:, 1]) / RayVelocity(W308, "group")(th, axis)
    tg = ray_quantities(_net(orient, "group"), [0], list(range(1, 5)))["time"][0]
    assert np.all(np.abs(tg - exact) < 0.05e-6)
    tp = ray_quantities(_net(orient, "phase"), [0], list(range(1, 5)))["time"][0]
    # along a given direction the phase speed (support function of the wavefront) is >= the ray speed (its radius),
    # so phase-velocity edges (Nowers Eq. 9) give systematically EARLY times
    assert np.all(tp <= tg + 0.02e-6)
    assert np.all(tg - tp > 0.05e-6)


def test_two_layer_matches_fermat():
    axis = np.radians(45.0)
    z_int = 12e-3
    orient = lambda x, z: np.where(np.asarray(z) > z_int, axis, np.nan)   # noqa: E731
    rv = RayVelocity(W308, "group")
    tgt = TGT[0]

    def t_of(xc):
        a = np.array([xc, z_int]) - SRC[0]
        b = tgt - np.array([xc, z_int])
        return np.hypot(*a) / 5800.0 + np.hypot(*b) / rv(np.arctan2(b[1], b[0]), axis)
    exact = minimize_scalar(t_of, bounds=(-20e-3, 20e-3), method="bounded").fun
    t = ray_quantities(_net(orient, "group"), [0], [1])["time"][0, 0]
    assert abs(t - exact) < 0.05e-6


def test_ogilvy_map_angles():
    w = lambda z: 19.5e-3 - np.asarray(z) * np.tan(np.radians(17.4))       # noqa: E731
    assert np.isclose(np.degrees(ogilvy_orientation(0.0, 10e-3, half_width=w)), 90)
    assert np.isclose(np.degrees(ogilvy_orientation(float(w(20e-3)), 20e-3, half_width=w)), 45)
    assert np.isclose(np.degrees(ogilvy_orientation(-float(w(20e-3)), 20e-3, half_width=w)), 135)
    cm = CellMap.from_function((-25e-3, 25e-3), (0, 55e-3), 1e-3, lambda x, z: ogilvy_orientation(x, z, half_width=w),
                               lambda x, z: np.abs(x) <= w(z))
    assert np.isnan(cm.lookup(24e-3, 1e-3)) and np.isfinite(cm.lookup(0.0, 30e-3))


def test_delay_table_tfm_equals_straight_ray_tfm():
    from undt_core.imaging.tfm import tfm_image, tfm_image_delays
    rng = np.random.default_rng(3)
    el = np.column_stack([np.linspace(-5e-3, 5e-3, 6), np.zeros(6)])
    time = np.arange(0, 20e-6, 20e-9)
    fmc = rng.normal(size=(6, 6, time.size))
    x = np.linspace(-4e-3, 4e-3, 9)
    z = np.linspace(10e-3, 14e-3, 5)
    X, Z = np.meshgrid(x, z)
    px = np.column_stack([X.ravel(), Z.ravel()])
    delays = np.hypot(px[None, :, 0] - el[:, None, 0], px[None, :, 1] - el[:, None, 1]) / 5800.0
    a = tfm_image(fmc, time, el, x, z, 5800.0)
    b = tfm_image_delays(fmc, time, delays).reshape(z.size, x.size)
    assert np.allclose(a, b, rtol=1e-12)
