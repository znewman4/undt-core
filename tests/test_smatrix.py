import numpy as np
import pytest

from undt_core.imaging.smatrix import (
    BRAIN_HWHM_TABLE,
    SMatrix,
    SMatrixParams,
    brain_filter,
    crack_length_from_hwhm,
    extract_smatrix,
    hwhm_from_smatrix,
    size_from_smatrix,
    subaperture_matrix,
)
from undt_core.inversion.error_models import gaussian_loglik
from undt_core.inversion.smatrix_observation import (
    SMatrixFeature,
    build_smatrix_library,
    smatrix_feature,
    smatrix_observation,
)
from undt_core.io.bristolfe import ForwardLibrary

C, FC, W = 5900.0, 5e6, 0.4e-3
T = 5e-6 + np.arange(800) * 5e-9                # 200 MHz around the echoes: linear interpolation ~exact at 5 MHz
N_EL = 32
EL = np.column_stack(((np.arange(N_EL) - (N_EL - 1) / 2) * 0.5e-3, np.zeros(N_EL)))


def _pulse(t):
    return np.exp(-((t / 0.3e-6) ** 2)) * np.sin(2 * np.pi * FC * t)


def _directivity(theta):
    return np.cos(theta) * np.sinc(W * np.sin(theta) / (C / FC))


def _fmc(points, delay=0.0):
    """Ray-model FMC of isotropic point scatterers with 2D spreading and the directivity BRAIN corrects for."""
    cube = np.zeros((N_EL, N_EL, T.size))
    for x, z in points:
        d = np.hypot(EL[:, 0] - x, EL[:, 1] - z)
        amp = _directivity(np.arctan2(EL[:, 0] - x, EL[:, 1] - z)) / np.sqrt(d)
        tof = (d[:, None] + d[None, :]) / C + delay
        cube += (amp[:, None] * amp[None, :])[..., None] * _pulse(T - tof[..., None])
    return cube


def _line(length, x0=1e-3, z0=20e-3, spacing=0.2e-3):
    k = max(1, int(round(length / spacing)) + 1)
    return [(x, z0) for x in x0 + np.linspace(-length / 2, length / 2, k)]


P = SMatrixParams(centre_freq=FC, el_width=W, brain_compat=False)


def test_point_scatterer_gives_flat_smatrix_after_corrections():
    p = (2e-3, 20e-3)
    s = extract_smatrix(_fmc([p]), T, EL, p, C, P)
    mag = np.abs(s.m)
    assert mag.std() / mag.mean() < 0.01
    raw = np.abs(extract_smatrix(_fmc([p]), T, EL, p, C,
                                 SMatrixParams(centre_freq=FC, el_width=W, brain_compat=False,
                                               directivity_correction=False, propagation_correction=False)).m)
    assert raw.std() / raw.mean() > 0.05      # uncorrected: spreading and directivity trends remain


def test_reciprocity_and_half_matrix_input_match_full_cube():
    cube = _fmc(_line(1e-3))
    s_full = extract_smatrix(cube, T, EL, (1e-3, 20e-3), C, P)
    assert np.allclose(s_full.m, s_full.m.T)
    tx, rx = np.triu_indices(N_EL)
    s_half = extract_smatrix(cube[tx, rx], T, EL, (1e-3, 20e-3), C, P, pairs=np.column_stack((tx, rx)))
    assert np.allclose(s_half.m, s_full.m)


def test_subaperture_windows_and_brain_centre_quirk():
    a, lo, hi = subaperture_matrix(10, 3, brain_compat=True)
    assert a.shape == (10, 7) and np.array_equal(a[:, 0], [1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    assert np.array_equal(a[:, 6], [0, 0, 0, 0, 0, 0, 1, 1, 1, 0])        # last window dropped
    assert np.array_equal(lo, np.arange(7)) and np.array_equal(hi, np.arange(7) + 3)
    a, lo, hi = subaperture_matrix(10, 3, brain_compat=False)
    assert a.shape == (10, 8) and np.array_equal(hi, np.arange(8) + 2)
    assert np.allclose(a.sum(0), 3)


def test_brain_filter_is_one_sided_gaussian_40db_down_at_half_bandwidth():
    n, dt = 1000, 40e-9
    f = brain_filter(n, dt, 5e6, 2.5e6)
    freq = np.linspace(0, 1 / dt, n)                                       # BRAIN's axis
    assert freq[np.argmax(f)] == pytest.approx(5e6, abs=1 / dt / n)
    assert np.all(f[freq > 7.6e6] == 0) and np.all(f[freq > 12.5e6] == 0)  # nothing near fs - fc
    edge = np.argmin(np.abs(freq - 7.4e6))
    assert 0.01 < f[edge] < 0.05


def _diag_smatrix(di, phi, brain_compat=True):
    p = SMatrixParams(brain_compat=brain_compat)
    return SMatrix(np.diag(di).astype(complex), phi, (0.0, 0.02), phi, 1.18e-3, p, np.zeros((2, 2)))


def test_hwhm_matches_gaussian_width_and_flags_edges():
    phi = np.radians(np.linspace(-40, 40, 161))
    sd = np.radians(8)
    s = _diag_smatrix(np.exp(-0.5 * ((phi - 0.05) / sd) ** 2), phi)
    dphi, i2, status = hwhm_from_smatrix(s)
    assert status == "ok" and phi[i2] == pytest.approx(0.05, abs=phi[1] - phi[0])
    assert dphi == pytest.approx(sd * np.sqrt(2 * np.log(2)), abs=phi[1] - phi[0])
    assert hwhm_from_smatrix(_diag_smatrix(np.exp(-phi), phi))[2] == "peak_at_edge"
    low = np.exp(-0.5 * ((phi + np.radians(36)) / sd) ** 2)               # lower half-max off the grid
    dphi, i2, status = hwhm_from_smatrix(_diag_smatrix(low, phi))
    assert status == "one_sided_low" and dphi == pytest.approx(sd * np.sqrt(2 * np.log(2)), abs=phi[1] - phi[0])
    assert np.isnan(size_from_smatrix(_diag_smatrix(np.exp(-phi), phi)).length)


def test_crack_length_lookup_step_and_clamps():
    assert crack_length_from_hwhm(0.5) == (0.55, False)                     # last row with HWHM > 0.5 is 0.5176
    hw = BRAIN_HWHM_TABLE[:, 1]
    for k in (0, 10, 40):
        assert crack_length_from_hwhm(hw[k] - 1e-6)[0] >= BRAIN_HWHM_TABLE[k, 0]
    assert crack_length_from_hwhm(2.0) == (5.0, True)                       # BRAIN: wide lobe -> LONGEST (quirk)
    assert crack_length_from_hwhm(0.01) == (0.05, True)
    assert crack_length_from_hwhm(2.0, brain_compat=False) == (0.05, True)  # corrected: monotone
    assert crack_length_from_hwhm(0.01, brain_compat=False) == (5.0, True)


def test_longer_line_scatterer_narrows_specular_lobe():
    widths = []
    for L in (1e-3, 2e-3, 4e-3):
        s = extract_smatrix(_fmc(_line(L)), T, EL, (1e-3, 20e-3), C, P)
        widths.append(hwhm_from_smatrix(s)[0])
    assert widths[0] > widths[1] > widths[2]


def test_abs_feature_is_robust_to_global_delay_when_refocused():
    feat = SMatrixFeature(box_x=(-1e-3, 3e-3), box_z=(18e-3, 22e-3), params=P, dx=0.05e-3)
    pts = _line(2e-3)
    y0, s0 = smatrix_observation(_fmc(pts), T, EL, C, feat)
    y1, s1 = smatrix_observation(_fmc(pts, delay=80e-9), T, EL, C, feat)
    assert s1.focal_point[1] > s0.focal_point[1]                              # delay absorbed as depth shift
    assert np.linalg.norm(y1 - y0) / np.linalg.norm(y0) < 0.05
    re0, re1 = np.real(s0.m).ravel(), np.real(s1.m).ravel()
    assert np.linalg.norm(re1 - re0) / np.linalg.norm(re0) > 0.5             # the RF-like part is not


def test_smatrix_library_feeds_profiled_likelihood_and_finds_truth():
    tx, rx = np.triu_indices(N_EL)
    sizes = np.array([0.5e-3, 2e-3, 4e-3])
    resp = np.stack([_fmc(_line(L))[tx, rx] for L in sizes])
    lib = ForwardLibrary(crack_sizes=sizes, responses=resp, dims=("crack", "pair", "time"), time=T,
                         tx=tx + 1, rx=rx + 1)
    feat = SMatrixFeature(box_x=(-2e-3, 4e-3), box_z=(18e-3, 22e-3), params=P, dx=0.1e-3)
    slib, smats = build_smatrix_library(lib, EL, C, feat)
    assert slib.dims == ("crack", "feature") and slib.responses.shape[0] == 3
    rng = np.random.default_rng(3)
    y = 7.0 * slib.responses[1] * (1 + 0.02 * rng.normal(size=slib.responses.shape[1]))
    r = gaussian_loglik(y, slib.responses, (0.02 * y.mean()) ** 2)
    assert np.argmax(r.log_likelihood) == 1 and r.gain[1] == pytest.approx(7.0, rel=0.05)
    assert smatrix_feature(smats[0], SMatrixFeature((0, 1), (0, 1), P, part="diag")).size == len(range(0, 25, 4))
