import numpy as np
import pytest

from undt_core.imaging.sizing import axis_angle_to_unit, brain_6db_rectangle, fwhm_along_axis, tip_to_tip

DX = 0.05e-3


def _grid(half=6e-3):
    x = np.arange(-half, half + DX / 2, DX) + 10e-3
    z = np.arange(-half, half + DX / 2, DX) + 30e-3
    return x, z, *np.meshgrid(x, z)


def _rect_image(L, W, angle, centre=(10e-3, 30e-3)):
    x, z, X, Z = _grid()
    u = axis_angle_to_unit(angle)
    n = np.array([-u[1], u[0]])
    a = (X - centre[0]) * u[0] + (Z - centre[1]) * u[1]
    b = (X - centre[0]) * n[0] + (Z - centre[1]) * n[1]
    img = ((np.abs(a) <= L / 2) & (np.abs(b) <= W / 2)).astype(float) + 0.01
    return img, x, z


@pytest.mark.parametrize("deg", [0.0, 30.0, 72.6, -45.0])
def test_brain_rectangle_recovers_length_and_axis(deg):
    img, x, z = _rect_image(4e-3, 0.4e-3, np.radians(deg))
    r = brain_6db_rectangle(img, x, z, min_image_pts=10)              # grid already fine: no up-sampling
    assert abs(r["length"] - 4e-3) < 2.5 * DX                         # pixel centres span L - 1 pixel
    ang = (np.degrees(r["angle"]) - deg + 90) % 180 - 90               # axis angle, modulo 180
    assert abs(ang) <= 1.0 + 1e-9                                      # 91 angles over 90 deg: 1 deg steps
    assert np.allclose(r["centre"], (10e-3, 30e-3), atol=2 * DX)
    m = brain_6db_rectangle(img, x, z, min_image_pts=10, method="max_length")
    assert m["length"] >= r["length"] - 1e-12


def test_brain_rectangle_upsamples_small_regions():
    img, x, z = _rect_image(4e-3, 1.0e-3, 0.3)
    xs, zs = x[::8], z[::8]
    coarse = img[::8, ::8]
    r = brain_6db_rectangle(coarse, xs, zs, min_image_pts=200)
    assert abs(r["length"] - 4e-3) < 8 * DX


def test_fwhm_of_gaussian():
    x, z, X, Z = _grid()
    sig = 0.8e-3
    img = np.exp(-((X - 10e-3) ** 2 + (Z - 30e-3) ** 2) / (2 * sig ** 2))
    w = fwhm_along_axis(img, x, z, (10e-3, 30e-3), axis_angle_to_unit(0.4), half_length=5e-3)
    assert abs(w - 2 * sig * np.sqrt(2 * np.log(2))) < 0.01e-3


def test_tip_to_tip_two_lobes():
    x, z, X, Z = _grid()
    u = axis_angle_to_unit(np.radians(-72.6))
    c = np.array([10e-3, 30e-3])
    img = sum(np.exp(-((X - p[0]) ** 2 + (Z - p[1]) ** 2) / (2 * 0.4e-3 ** 2)) * a
              for p, a in ((c + 2e-3 * u, 1.0), (c - 2e-3 * u, 0.5)))
    r = tip_to_tip(img, x, z, c, u, half_length=5e-3)
    assert abs(r["separation"] - 4e-3) < 0.02e-3
    assert abs(r["second_dB"] - 20 * np.log10(0.5)) < 0.2
    single = np.exp(-((X - c[0]) ** 2 + (Z - c[1]) ** 2) / (2 * 0.4e-3 ** 2))
    assert np.isnan(tip_to_tip(single, x, z, c, u, half_length=5e-3)["separation"])
