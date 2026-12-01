"""External defect library of full-circle, multi-mode S-matrices (:class:`SMatrix360`), on disk.

Layout under a library root (see ``docs/library.md``)::

    <root>/README.md                                  the guide (written by write_readme)
    <root>/index.csv                                  one row per view; rebuilt by rebuild_index
    <root>/<type>/_tables/<size>/smatrix_h<h>mm.h5    S-matrix tables, defect frame, one per mesh
    <root>/<type>/_tables/<size>/metadata.yaml        geometry, material, model, checks, warnings
    <root>/<type>/_tables/<size>/*.png                domain, S-matrix maps, checks
    <root>/<type>/orient_<+ddd.d>deg/<size>/          one view per placed orientation
        metadata.yaml  (points to the table; orientation; reference TFM setup)  + *.png
    (orientation-free defects, e.g. circular voids, use orient_any)

Defect frame: centred on the S-matrix reference point, major axis along +z (polar angle pi/2; arim's
crack frame). Orientation psi = angle of the major axis from +x towards +z in the specimen;
:func:`place` returns ``table.rotated(psi - pi/2)``. A table is stored once; views never copy it.
"""
from __future__ import annotations

import csv
import datetime as _dt
from pathlib import Path

import numpy as np
import yaml

from .smatrix360 import SMatrix360

FORMAT = "undt_core.defect_library/1"
TABLES = "_tables"
INDEX_COLUMNS = ("type", "orientation_deg", "size_label", "view_dir", "table_dir", "production_h_mm", "tables_h_mm",
                 "modes", "f_min_MHz", "f_max_MHz", "n_angles", "status", "validity", "n_accuracy_warnings",
                 "warned_modes", "updated")


def orientation_label(orientation_deg) -> str:
    """``orient_+090.0deg`` (axis angle wrapped onto (-90, 90]) or ``orient_any`` for None."""
    if orientation_deg is None:
        return "orient_any"
    a = (float(orientation_deg) + 90.0) % 180.0 - 90.0
    if np.isclose(a, -90.0):
        a = 90.0
    return f"orient_{a:+06.1f}deg"


def table_dir(root, dtype: str, size_label: str) -> Path:
    return Path(root) / dtype / TABLES / size_label


def view_dir(root, dtype: str, orientation_deg, size_label: str) -> Path:
    return Path(root) / dtype / orientation_label(orientation_deg) / size_label


def table_file(h_mm: float) -> str:
    return f"smatrix_h{h_mm:.3f}mm.h5"


def place(table: SMatrix360, orientation_deg) -> SMatrix360:
    """The table of a defect whose major axis is at ``orientation_deg`` (None: unchanged)."""
    if orientation_deg is None:
        return table
    return table.rotated(np.radians(float(orientation_deg)) - np.pi / 2)


# ---------------------------------------------------------------- YAML helpers
def _plain(x):
    """Numpy / Path values -> plain YAML-safe Python."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, Path):
        return x.as_posix()
    return x


def _write_yaml(path: Path, data: dict) -> None:
    path.write_text(yaml.safe_dump(_plain(data), sort_keys=False, allow_unicode=True, width=110), encoding="utf-8")


def read_metadata(path) -> dict:
    p = Path(path)
    p = p / "metadata.yaml" if p.is_dir() else p
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def _save_figures(d: Path, figures: dict | None) -> list:
    names = []
    for name, fig in (figures or {}).items():
        fig.savefig(d / name, dpi=130, bbox_inches="tight")
        names.append(name)
    return names


# ---------------------------------------------------------------- tables
def write_table(root, dtype: str, size_label: str, table: SMatrix360, *, h_mm: float | None, metadata: dict,
                production: bool = True, figures: dict | None = None, overwrite: bool = False,
                key: str | None = None) -> Path:
    """Store ``table`` (defect frame) as the entry's mesh-``h_mm`` table and merge ``metadata``.

    ``metadata`` is the entry-level description (geometry, material, model, status, validity...);
    the per-table record (file, modes, band, grid, accuracy warnings, checks passed in
    ``metadata["checks"]``) is kept under ``tables[<h>]``. ``production`` marks the table read by
    default. Existing files are refused unless ``overwrite``. ``key`` names a table that is not a single mesh
    (e.g. ``"richardson"`` for an extrapolation of two meshes; ``h_mm`` may then be None); default ``f"{h_mm:.3f}"``.
    """
    d = table_dir(root, dtype, size_label)
    d.mkdir(parents=True, exist_ok=True)
    if key is None:
        key = f"{h_mm:.3f}"
    single_mesh = h_mm is not None and key == f"{h_mm:.3f}"
    f = d / (table_file(h_mm) if single_mesh else f"smatrix_{key}.h5")
    if f.exists() and not overwrite:
        raise FileExistsError(f"{f} exists (overwrite=False)")
    table.save(f)
    meta_p = d / "metadata.yaml"
    old = read_metadata(meta_p) if meta_p.exists() else {}
    tables = dict(old.get("tables", {}))
    md = dict(metadata)
    checks = md.pop("checks", None)
    tables[key] = {
        "file": f.name, "h_mm": None if h_mm is None else float(h_mm), "modes": sorted(table.s), "n_angles": table.n_angles,
        "f_min_MHz": float(table.freqs[0] / 1e6), "f_max_MHz": float(table.freqs[-1] / 1e6),
        "df_kHz": float(np.diff(table.freqs[:2])[0] / 1e3) if table.freqs.size > 1 else None,
        "accuracy_warnings": table.meta.get("accuracy_warnings", []), "checks": checks,
        "written": _dt.datetime.now().isoformat(timespec="seconds")}
    out = {**old, **md, "format": FORMAT, "type": dtype, "size_label": size_label, "tables": tables}
    if production or "production_key" not in out:
        out["production_key"] = key
        out["production_h_mm"] = None if h_mm is None else float(h_mm)
    out["figures"] = sorted(set(old.get("figures", [])) | set(_save_figures(d, figures)))
    _write_yaml(meta_p, out)
    return f


def production_key(meta: dict) -> str:
    return meta.get("production_key") or f"{float(meta['production_h_mm']):.3f}"


def read_table(root, dtype: str, size_label: str, h_mm: float | None = None, *, key: str | None = None) -> SMatrix360:
    """The entry's table: by ``key``, by mesh ``h_mm``, or (default) the production table."""
    d = table_dir(root, dtype, size_label)
    meta = read_metadata(d)
    k = key if key is not None else (f"{float(h_mm):.3f}" if h_mm is not None else production_key(meta))
    rec = meta["tables"].get(k)
    if rec is None:
        raise KeyError(f"{d}: no table {k!r} (has {sorted(meta['tables'])})")
    return SMatrix360.load(d / rec["file"])


def mesh_tables(meta: dict) -> dict:
    """``{h_mm: key}`` of the tables that are single meshes (excludes extrapolations and keys without h)."""
    return {float(r["h_mm"]): k for k, r in meta["tables"].items() if r.get("h_mm") is not None and k == f"{float(r['h_mm']):.3f}"}


# ---------------------------------------------------------------- views
def write_view(root, dtype: str, orientation_deg, size_label: str, *, metadata: dict | None = None,
               figures: dict | None = None) -> Path:
    """A view folder for one placed orientation: metadata pointing to the table, plus figures."""
    d = view_dir(root, dtype, orientation_deg, size_label)
    d.mkdir(parents=True, exist_ok=True)
    tmeta = read_metadata(table_dir(root, dtype, size_label))
    meta_p = d / "metadata.yaml"
    old = read_metadata(meta_p) if meta_p.exists() else {}
    rel = Path("..") / ".." / TABLES / size_label
    rotation = None if orientation_deg is None else float(np.degrees(np.radians(orientation_deg) - np.pi / 2))
    out = {**old, **(metadata or {}), "format": FORMAT, "type": dtype, "size_label": size_label,
           "orientation_deg": None if orientation_deg is None else float(orientation_deg),
           "rotation_from_defect_frame_deg": rotation, "table_dir": rel.as_posix(),
           "status": tmeta.get("status"), "validity": tmeta.get("validity")}
    out["figures"] = sorted(set(old.get("figures", [])) | set(_save_figures(d, figures)))
    _write_yaml(meta_p, out)
    return d


# ---------------------------------------------------------------- index and guide
def rebuild_index(root) -> list[dict]:
    """Rescan every view's metadata and write ``<root>/index.csv``; returns the rows."""
    root = Path(root)
    rows = []
    for mp in sorted(root.glob("*/orient_*/*/metadata.yaml")):
        v = read_metadata(mp)
        td = (mp.parent / v["table_dir"]).resolve()
        t = read_metadata(td)
        prod = t["tables"][production_key(t)]
        warns = prod.get("accuracy_warnings") or []
        rows.append({
            "type": v["type"], "orientation_deg": "" if v["orientation_deg"] is None else f"{v['orientation_deg']:.1f}",
            "size_label": v["size_label"], "view_dir": mp.parent.relative_to(root).as_posix(),
            "table_dir": td.relative_to(root.resolve()).as_posix(), "production_h_mm": production_key(t),
            "tables_h_mm": ";".join(sorted(t["tables"])), "modes": ";".join(prod["modes"]),
            "f_min_MHz": prod["f_min_MHz"], "f_max_MHz": prod["f_max_MHz"], "n_angles": prod["n_angles"],
            "status": t.get("status", ""), "validity": t.get("validity", ""), "n_accuracy_warnings": len(warns),
            "warned_modes": ";".join(sorted({m for w in warns for m in w["modes"]})),
            "updated": _dt.date.today().isoformat()})
    with (root / "index.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return rows


def load_index(root) -> list[dict]:
    with (Path(root) / "index.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
