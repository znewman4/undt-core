"""Interfaces to external software: BristolFE, BRAIN (brain1) and ARIM.

undt-core never copies these packages. They stay in their own folders, and this module
is the one place that records where they are, so scripts do not hard-code the paths.

Defaults assume everything sits under ``C:\\Research``. Override any of them with an
environment variable:

    UNDT_RESEARCH_ROOT   parent folder (default C:\\Research)
    UNDT_BRISTOLFE       BristolFE root  (default <root>/BristolFE)
    UNDT_BRAIN           BRAIN root      (default <root>/brain1)
    UNDT_ARIM            ARIM root       (default <root>/arim-master)

Python-side BristolFE / BRAIN *data* interfaces live in :mod:`undt_core.io`
(``bristolfe``, ``real_fmc``, ``brain_expdata``, ``brain_hmc``). MATLAB-side export
helpers live in ``undt-core/matlab`` (see :func:`matlab_addpath`).
"""
from __future__ import annotations

import os
from pathlib import Path

RESEARCH_ROOT = Path(os.environ.get("UNDT_RESEARCH_ROOT", r"C:\Research"))
BRISTOLFE_ROOT = Path(os.environ.get("UNDT_BRISTOLFE", RESEARCH_ROOT / "BristolFE"))
BRAIN_ROOT = Path(os.environ.get("UNDT_BRAIN", RESEARCH_ROOT / "brain1"))
ARIM_ROOT = Path(os.environ.get("UNDT_ARIM", RESEARCH_ROOT / "arim-master"))

#: BristolFE MATLAB code folder (what the MATLAB scripts add with ``addpath(genpath(...))``).
BRISTOLFE_CODE = BRISTOLFE_ROOT / "code"
#: undt-core's own MATLAB helpers (export_forward_library.m, export_brain_smatrix.m, ...).
UNDT_MATLAB = Path(__file__).resolve().parents[2] / "matlab"


def paths() -> dict[str, Path]:
    """All external locations, by name."""
    return {
        "bristolfe": BRISTOLFE_ROOT,
        "bristolfe_code": BRISTOLFE_CODE,
        "brain": BRAIN_ROOT,
        "arim": ARIM_ROOT,
        "undt_matlab": UNDT_MATLAB,
    }


def check() -> dict[str, bool]:
    """``{name: exists}`` for every external location."""
    return {name: p.exists() for name, p in paths().items()}


def matlab_addpath(*names: str) -> str:
    """MATLAB command adding external code to the path, e.g. for ``matlab -batch``.

    ``names`` from :func:`paths` (default: BristolFE code, BRAIN and undt-core's MATLAB helpers).
    """
    chosen = names or ("bristolfe_code", "brain", "undt_matlab")
    table = paths()
    return " ".join(f"addpath(genpath('{table[n]}'));" for n in chosen)


def import_arim():
    """Import ARIM, with a clear message if it is not installed in this environment.

    ARIM is a pip-installable package; install it from its own folder rather than copying it::

        pip install -e C:\\Research\\arim-master
    """
    try:
        import arim
    except ImportError as exc:
        raise ImportError(
            f"arim is not installed in this environment. Install it from its own folder: "
            f'pip install -e "{ARIM_ROOT}"'
        ) from exc
    return arim


__all__ = [
    "ARIM_ROOT",
    "BRAIN_ROOT",
    "BRISTOLFE_CODE",
    "BRISTOLFE_ROOT",
    "RESEARCH_ROOT",
    "UNDT_MATLAB",
    "check",
    "import_arim",
    "matlab_addpath",
    "paths",
]
