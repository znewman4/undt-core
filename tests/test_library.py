import numpy as np
import pytest

from undt_core.scattering import library as lib
from undt_core.scattering.smatrix360 import SMatrix360, make_angles


def _table(n=16, nf=3, seed=0):
    rng = np.random.default_rng(seed)
    s = {m: rng.normal(size=(nf, n, n)) + 1j * rng.normal(size=(nf, n, n)) for m in ("LL", "TT")}
    return SMatrix360(freqs=np.linspace(1e6, 3e6, nf), angles=make_angles(n), s=s, c_l=5800.0, c_s=3150.0)


def test_orientation_label_wraps_axis():
    assert lib.orientation_label(None) == "orient_any"
    assert lib.orientation_label(90) == "orient_+090.0deg"
    assert lib.orientation_label(-90) == "orient_+090.0deg"          # same axis
    assert lib.orientation_label(107.4) == "orient_-072.6deg"
    assert lib.orientation_label(0) == "orient_+000.0deg"


def test_place_is_rotation_from_defect_frame():
    t = _table(n=16)
    step = 360 / 16
    # psi = 90 deg is the defect frame itself
    assert np.allclose(lib.place(t, 90).s["LL"], t.s["LL"])
    # psi = 90 + one step: rotation by one grid step = np.roll on both axes
    p = lib.place(t, 90 + step)
    assert np.allclose(p.s["LL"], np.roll(t.s["LL"], (1, 1), axis=(1, 2)), atol=1e-10)
    assert lib.place(t, None) is t


def test_write_read_table_view_and_index(tmp_path):
    t = _table()
    t.add_accuracy_warning("TT", 2.5e6, 3e6, "test flag")
    meta = {"geometry": {"shape": "segment", "length_mm": np.float64(2.0)}, "status": "provisional",
            "validity": "interior-only", "checks": {"contour_dB": np.float32(-40.0)}}
    f = lib.write_table(tmp_path, "crack", "2.0mm", t, h_mm=0.1, metadata=meta)
    assert f.name == "smatrix_h0.100mm.h5"
    with pytest.raises(FileExistsError):
        lib.write_table(tmp_path, "crack", "2.0mm", t, h_mm=0.1, metadata=meta)
    t05 = _table(seed=1)
    lib.write_table(tmp_path, "crack", "2.0mm", t05, h_mm=0.05, metadata={"status": "provisional"}, production=False)
    back = lib.read_table(tmp_path, "crack", "2.0mm")                     # production = 0.10
    assert np.allclose(back.s["LL"], t.s["LL"].astype(np.complex64))
    assert back.accuracy_warnings_for("TT", [3e6])
    assert np.allclose(lib.read_table(tmp_path, "crack", "2.0mm", 0.05).s["TT"], t05.s["TT"].astype(np.complex64))
    m = lib.read_metadata(lib.table_dir(tmp_path, "crack", "2.0mm"))
    assert m["production_h_mm"] == 0.1 and set(m["tables"]) == {"0.100", "0.050"}
    assert m["tables"]["0.100"]["checks"]["contour_dB"] == -40.0 and m["geometry"]["length_mm"] == 2.0
    lib.write_view(tmp_path, "crack", -72.6, "2.0mm", metadata={"note": "fusion face"})
    lib.write_view(tmp_path, "crack", 90, "2.0mm")
    rows = lib.rebuild_index(tmp_path)
    assert len(rows) == 2
    r = {row["orientation_deg"]: row for row in lib.load_index(tmp_path)}
    assert r["-72.6"]["warned_modes"] == "TT" and r["-72.6"]["tables_h_mm"] == "0.050;0.100"
    v = lib.read_metadata(lib.view_dir(tmp_path, "crack", -72.6, "2.0mm"))
    assert np.isclose(v["rotation_from_defect_frame_deg"], -162.6)
    assert (lib.view_dir(tmp_path, "crack", -72.6, "2.0mm") / v["table_dir"]).resolve() == \
        lib.table_dir(tmp_path, "crack", "2.0mm").resolve()


def test_named_table_as_production(tmp_path):
    t1, t2 = _table(seed=2), _table(seed=3)
    lib.write_table(tmp_path, "crack", "0.5mm", t1, h_mm=0.05, metadata={"status": "x"})
    lib.write_table(tmp_path, "crack", "0.5mm", t2, h_mm=None, key="richardson", metadata={"status": "x"})
    m = lib.read_metadata(lib.table_dir(tmp_path, "crack", "0.5mm"))
    assert m["production_key"] == "richardson" and m["tables"]["richardson"]["file"] == "smatrix_richardson.h5"
    assert np.allclose(lib.read_table(tmp_path, "crack", "0.5mm").s["LL"], t2.s["LL"].astype(np.complex64))
    assert np.allclose(lib.read_table(tmp_path, "crack", "0.5mm", 0.05).s["LL"], t1.s["LL"].astype(np.complex64))
    assert lib.mesh_tables(m) == {0.05: "0.050"}
    lib.write_view(tmp_path, "crack", 0.0, "0.5mm")
    assert lib.rebuild_index(tmp_path)[0]["production_h_mm"] == "richardson"
