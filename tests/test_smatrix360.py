"""SMatrix360: validation, periodic interpolation, rotation, HDF5 round trip, and agreement with arim."""
import numpy as np
import pytest

from undt_core.scattering.smatrix360 import MODES, SMatrix360, make_angles, wrap_angle


def smooth_s(phi_in, phi_out, f):
    """A smooth, 2*pi-periodic test 'S-matrix' that can be evaluated exactly at any angle."""
    phi_in, phi_out, f = np.broadcast_arrays(phi_in, phi_out, f)
    return (1 + 0.5 * np.cos(phi_in - phi_out)) * np.exp(1j * (2 * np.cos(phi_in) + np.sin(phi_out))) * (1 + f / 1e6)


@pytest.fixture
def table():
    n, freqs = 90, np.array([1e6, 2e6, 3e6])
    a = make_angles(n)
    # Layout [k, j_out, i_in]: broadcast f over axis 0, phi_out over axis 1, phi_in over axis 2.
    s = smooth_s(a[None, None, :], a[None, :, None], freqs[:, None, None])
    return SMatrix360(freqs=freqs, angles=a, s={"LL": s, "LT": 0.5 * s}, c_l=5800.0, c_s=3150.0)


# ------------------------------------------------------------------ validation
def test_make_angles_matches_arim_convention():
    a = make_angles(8)
    assert a[0] == -np.pi and np.isclose(a[-1], np.pi - 2 * np.pi / 8)


def test_wrap_angle():
    np.testing.assert_allclose(wrap_angle([np.pi, 3 * np.pi / 2, -np.pi, 0.1 + 4 * np.pi]),
                               [-np.pi, -np.pi / 2, -np.pi, 0.1], atol=1e-12)


def test_construction_and_properties(table):
    assert table.n_angles == 90 and np.isclose(table.step, np.radians(4))
    assert set(table.s) == {"LL", "LT"} and table.s["LL"].dtype == complex


def test_caller_dict_is_not_modified(table):
    original = {"LL": table.s["LL"].real}           # a float array
    SMatrix360(freqs=table.freqs, angles=table.angles, s=original, c_l=1.0, c_s=1.0)
    assert original["LL"].dtype == float             # still the caller's own float array


@pytest.mark.parametrize("bad_angles", [np.linspace(-np.pi, np.pi, 90),           # endpoint included
                                        np.linspace(-np.pi / 2, np.pi / 2, 90),  # half circle
                                        make_angles(90) + 0.01])                 # shifted grid
def test_rejects_non_standard_angle_grid(table, bad_angles):
    with pytest.raises(ValueError, match="make_angles"):
        SMatrix360(freqs=table.freqs, angles=bad_angles, s=table.s, c_l=1.0, c_s=1.0)


def test_rejects_wrong_shape_and_unknown_mode(table):
    with pytest.raises(ValueError, match="shape"):
        SMatrix360(freqs=table.freqs[:2], angles=table.angles, s=table.s, c_l=1.0, c_s=1.0)
    with pytest.raises(ValueError, match="unknown mode"):
        SMatrix360(freqs=table.freqs, angles=table.angles, s={"LS": table.s["LL"]}, c_l=1.0, c_s=1.0)


# ------------------------------------------------------------------ interpolation
def test_interpolation_exact_at_grid_points(table):
    a = table.angles
    got = table.interpolate("LL", a[None, :], a[:, None])          # [k, out, in], as the stored layout
    np.testing.assert_allclose(got, table.s["LL"], rtol=0, atol=1e-12)


def test_interpolation_between_grid_points(table):
    rng = np.random.default_rng(0)
    p_in, p_out = rng.uniform(-np.pi, np.pi, 500), rng.uniform(-np.pi, np.pi, 500)
    got = table.interpolate("LL", p_in, p_out)
    exact = smooth_s(p_in, p_out, table.freqs[:, None])
    assert np.max(np.abs(got - exact)) / np.max(np.abs(exact)) < 1e-4


def test_interpolation_is_periodic_and_continuous_across_the_seam(table):
    eps = 1e-7
    left = table.interpolate("LL", np.pi - eps, 0.3)
    right = table.interpolate("LL", -np.pi + eps, 0.3)
    np.testing.assert_allclose(left, right, atol=1e-5)
    np.testing.assert_allclose(table.interpolate("LT", 0.7 + 2 * np.pi, -1.1 - 4 * np.pi),
                               table.interpolate("LT", 0.7, -1.1), atol=1e-12)


def test_interpolation_broadcasts_to_a_matrix(table):
    out = table.interpolate("LL", np.zeros((5, 1)), np.zeros((1, 7)))
    assert out.shape == (3, 5, 7)


def test_frequency_interpolation_linear_inside_zero_outside(table):
    v = table.interpolate("LL", 0.2, -0.4, freqs=[0.5e6, 1.5e6, 3e6, 3.5e6])
    v_tab = table.interpolate("LL", 0.2, -0.4)
    np.testing.assert_allclose(v[1], 0.5 * (v_tab[0] + v_tab[1]), atol=1e-12)
    np.testing.assert_allclose(v[2], v_tab[2], atol=1e-12)
    assert v[0] == 0 and v[3] == 0


def test_missing_mode_raises(table):
    with pytest.raises(KeyError):
        table.interpolate("TT", 0.0, 0.0)


# ------------------------------------------------------------------ rotation
def test_rotation_by_whole_grid_steps_equals_roll(table):
    r = table.rotated(5 * table.step)
    # S'(phi_in, phi_out) = S(phi_in - phi, phi_out - phi): shift both angle axes by +5 indices.
    np.testing.assert_allclose(r.s["LL"], np.roll(table.s["LL"], (5, 5), axis=(1, 2)), atol=1e-10)


def test_rotation_round_trip_and_arbitrary_angle(table):
    phi = 0.37
    back = table.rotated(phi).rotated(-phi)
    np.testing.assert_allclose(back.s["LL"], table.s["LL"], atol=1e-10)
    r = table.rotated(phi)
    a = table.angles
    exact = smooth_s(a[None, None, :] - phi, a[None, :, None] - phi, table.freqs[:, None, None])
    assert np.max(np.abs(r.s["LL"] - exact)) / np.max(np.abs(exact)) < 1e-6   # smooth table: band-limited
    assert np.isclose(r.meta["rotation_rad"], phi)


# ------------------------------------------------------------------ HDF5
def test_hdf5_round_trip(table, tmp_path):
    table.meta["defect"] = {"type": "test", "length_m": 4e-3}
    p = tmp_path / "t.h5"
    table.save(p, dtype=np.complex128)
    t2 = SMatrix360.load(p)
    assert set(t2.s) == set(table.s) and t2.meta == table.meta and t2.c_s == table.c_s
    for m in table.s:
        np.testing.assert_array_equal(t2.s[m], table.s[m])


def test_load_rejects_other_files(tmp_path):
    import h5py
    p = tmp_path / "other.h5"
    with h5py.File(p, "w") as f:
        f["x"] = 1
    with pytest.raises(ValueError, match="not an SMatrix360"):
        SMatrix360.load(p)


# ------------------------------------------------------------------ agreement with arim (Bristol reference)
def test_from_function_and_rotation_match_arim_crack():
    """Tabulate arim's analytical crack S-matrix, then check rotation against arim.scat.rotate_matrix
    and interpolation against arim evaluated directly off the grid."""
    arim_scat = pytest.importorskip("arim.scat")
    c_l, c_s, rho, a_len, f = 5800.0, 3150.0, 8000.0, 4e-3, 2e6

    def crack(p_in, p_out, freq):
        return arim_scat.crack_2d_scat(p_in, p_out, freq, a_len, c_l, c_s, rho)

    t = SMatrix360.from_function(crack, [f], 90, c_l=c_l, c_s=c_s)
    for m in MODES:
        np.testing.assert_allclose(t.rotated(0.3).s[m][0], arim_scat.rotate_matrix(t.s[m][0], 0.3), atol=1e-10)
    rng = np.random.default_rng(1)
    p_in, p_out = rng.uniform(-np.pi, np.pi, 200), rng.uniform(-np.pi, np.pi, 200)
    direct = crack(p_in, p_out, f)
    for m in MODES:
        got = t.interpolate(m, p_in, p_out)[0]
        err = np.max(np.abs(got - direct[m])) / np.max(np.abs(t.s[m]))
        assert err < 1e-2, (m, err)


# ---------------------------------------------------------------- accuracy warnings
def test_accuracy_warning_emitted_only_in_flagged_mode_and_band(tmp_path):
    import warnings as _w
    from undt_core.scattering.smatrix360 import SMatrix360, SMatrixAccuracyWarning, make_angles
    f = np.array([1e6, 2e6, 3e6])
    n = 8
    s = {m: np.ones((3, n, n), complex) for m in ("LL", "TT")}
    t = SMatrix360(freqs=f, angles=make_angles(n), s=s, c_l=5800.0, c_s=3100.0)
    t.add_accuracy_warning(["TT"], 2.5e6, 3.5e6, "mesh spot check", est_err_db=-17.5)
    with _w.catch_warnings():
        _w.simplefilter("error", SMatrixAccuracyWarning)
        t.interpolate("LL", 0.1, 0.2)                     # other mode: silent
        t.interpolate("TT", 0.1, 0.2, freqs=[1.5e6])      # outside band: silent
    with pytest.warns(SMatrixAccuracyWarning, match="mesh spot check"):
        t.interpolate("TT", 0.1, 0.2, freqs=[3e6])
    with pytest.warns(SMatrixAccuracyWarning):
        t.interpolate("TT", 0.1, 0.2)                     # table freqs include 3 MHz
    # survives rotation and HDF5, and rotated copies do not share the list
    r = t.rotated(0.3)
    r.add_accuracy_warning("LL", 0.0, 1e7, "only on the rotated copy")
    assert len(t.meta["accuracy_warnings"]) == 1 and len(r.meta["accuracy_warnings"]) == 2
    t.save(tmp_path / "w.h5")
    back = SMatrix360.load(tmp_path / "w.h5")
    assert back.accuracy_warnings_for("TT", [3e6])[0]["est_err_db"] == -17.5
    assert back.accuracy_warnings_for("TT", [1e6]) == []
    with pytest.raises(ValueError):
        t.add_accuracy_warning("XY", 0, 1, "bad mode")
