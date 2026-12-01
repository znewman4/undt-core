import numpy as np

from undt_core.forward.contact_smatrix import PlacedSMatrix, ray_to_polar, synthesize_contact_fmc
from undt_core.scattering.smatrix360 import SMatrix360, make_angles


def _smooth_table(n=72):
    a = make_angles(n)
    pi_, po_ = np.meshgrid(a, a, indexing="xy")
    s = np.stack([(1 + 0.5 * np.cos(pi_ - 0.3) + 0.3 * np.sin(2 * po_)) * np.exp(1j * (po_ + 0.2 * f)) for f in (1, 2, 3)])
    return SMatrix360(freqs=np.array([1e6, 2e6, 3e6]), angles=a, s={"LL": s}, c_l=5800.0, c_s=3150.0)


def test_ray_to_polar():
    # element straight above the flaw (ray pointing down, theta = 0): flaw->element is -z, polar -90 deg
    assert np.isclose(ray_to_polar(0.0), -np.pi / 2)
    # element up-left of the flaw (ray towards +x, theta = 45 deg): flaw->element (-1, -1), polar -135 deg
    assert np.isclose(ray_to_polar(np.pi / 4), -3 * np.pi / 4)


def test_placed_equals_rotated_table_query():
    t = _smooth_table()
    th_t, th_r = np.radians([10.0, 40.0]), np.radians([-20.0, 5.0, 33.0])
    p = PlacedSMatrix(t, (0.01, 0.03), orientation_deg=-72.6)
    rot = t.rotated(np.radians(-72.6) - np.pi / 2)
    ref = rot.interpolate("LL", ray_to_polar(th_t)[:, None], ray_to_polar(th_r)[None, :], freqs=[2e6])
    assert np.allclose(p.interpolate(th_t, th_r, [2e6]), ref, atol=1e-6)
    q = PlacedSMatrix(rot, (0.01, 0.03))          # table already in the specimen frame
    assert np.allclose(q.interpolate(th_t, th_r, [2e6]), ref, atol=1e-12)


def test_synthesis_runs_with_placed_table():
    t = _smooth_table()
    el = np.column_stack([np.linspace(-0.01, 0.01, 4), np.zeros(4)])
    time = np.arange(0, 30e-6, 20e-9)
    force = np.sin(2 * np.pi * 2e6 * time) * np.exp(-((time - 2e-6) / 0.5e-6) ** 2)
    out = synthesize_contact_fmc(el, el, PlacedSMatrix(t, (0.0, 0.03), 90.0), time, force,
                                 c_l=5800.0, c_s=3150.0, rho=8000.0, width=0.7e-3)
    assert out.shape == (4, 4, time.size) and np.all(np.isfinite(out)) and np.abs(out).max() > 0


def test_focal_sample_operator_matches_time_domain_extraction():
    from undt_core.forward.contact_smatrix import focal_sample_operator
    from undt_core.imaging.smatrix import SMatrixParams, extract_smatrix, smatrix_from_focal_samples
    t = _smooth_table(n=90)
    t = SMatrix360(freqs=np.linspace(0.3e6, 3.7e6, 69), angles=t.angles,
                   s={"LL": np.repeat(t.s["LL"][1:2], 69, axis=0) * np.exp(1j * np.linspace(0, 1, 69))[:, None, None]},
                   c_l=5800.0, c_s=3150.0)
    el = np.column_stack([np.arange(16) * 1e-3 - 7.5e-3, np.zeros(16)])
    centre = (3e-3, 20e-3)
    dt = 20e-9
    time = np.arange(0, 40e-6, dt)
    T = 5 / 2e6
    tau = time - 2e-6
    force = np.where(np.abs(tau) <= T / 2, 0.5 * (1 + np.cos(2 * np.pi * tau / T)) * np.sin(2 * np.pi * 2e6 * tau), 0.0)
    kw = dict(c_l=5800.0, c_s=3150.0, rho=8000.0, width=0.7e-3)
    placed = PlacedSMatrix(t, centre, orientation_deg=-72.6)
    fmc = synthesize_contact_fmc(el, el, placed, time, force, **kw)
    params = SMatrixParams(centre_freq=2e6, fract_bandwidth=1.0, aperture_els=4, el_width=0.7e-3, brain_compat=False)
    ref = extract_smatrix(fmc, time - 2e-6, el, centre, 5800.0, params)
    f = np.arange(0.4e6, 3.6e6 + 1, 25e3)
    A = focal_sample_operator(el, centre, f, force, time, time_zero=2e-6, wave_speed=5800.0,
                              centre_freq=2e6, fract_bandwidth=1.0, **kw)
    _, th = (lambda r: r)(np.zeros(16)), np.arctan2(centre[0] - el[:, 0], centre[1] - el[:, 1])
    q = np.einsum("kij,kij->ij", A, np.conj(placed.interpolate(th, th, f)))
    S, *_ = smatrix_from_focal_samples(q, el, centre, 5800.0, params)
    rel = np.linalg.norm(S - ref.m) / np.linalg.norm(ref.m)
    assert rel < 0.02, rel


def test_ray_synthesis_reduces_to_straight_rays_in_isotropic_medium():
    from undt_core.forward.contact_smatrix import element_rays, synthesize_ray_fmc
    t = _smooth_table()
    el = np.column_stack([np.linspace(-0.01, 0.01, 5), np.zeros(5)])
    centre = (0.004, 0.025)
    time = np.arange(0, 30e-6, 20e-9)
    force = np.sin(2 * np.pi * 2e6 * time) * np.exp(-((time - 2e-6) / 0.5e-6) ** 2)
    kw = dict(c_l=5800.0, c_s=3150.0, rho=8000.0, width=0.7e-3)
    placed = PlacedSMatrix(t, centre, 60.0)
    ref = synthesize_contact_fmc(el, el, placed, time, force, **kw)
    r, th = element_rays(el, centre)
    rays = {"time": r / 5800.0, "length": r, "depart": th, "arrive": th}
    out = synthesize_ray_fmc(placed, time, force, rays_tx=rays, rays_rx=rays, **kw)
    assert np.linalg.norm(out - ref) / np.linalg.norm(ref) < 1e-10
