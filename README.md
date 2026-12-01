# undt-core

Reusable ultrasonic NDT engines shared by every experiment repository.
Experiments **import** from here and never copy the code.

```
C:\Research\
├── undt-core\            <- this repo: the engines (pip install -e)
├── weld-experiment\      <- an experiment: scripts, configs, results, analysis only
├── PYTHON-rul-pipeline-v0\   prognosis chain (imports undt_core for NDT stages)
│   └── ultrasonic-forward-model\   forward-model experiments (imports undt_core)
├── BristolFE\  brain1\  arim-master\   external software, left untouched
```

## Install

```powershell
pip install -e C:\Research\undt-core            # add [dev] for pytest
pip install -e C:\Research\arim-master          # only if you want ARIM (optional)
```

`-e` (editable) means any edit to `undt-core` is seen immediately by every experiment.
Install it into each Python environment you use (the global Python 3.14, and any `.venv`).

## What is in it

| Module | What | Came from |
|---|---|---|
| `undt_core.array` | linear-array element coordinates; uniform sparse subsets (`uniform_subset_indices`), sub-FMC selection (`fmc_subset`), FE surface-node strip weights (`strip_node_weights`) | UFM `experiment_io.py` + rul `synthetic/forward_toy.py` (same function, merged); subsets new (weld-experiment) |
| `undt_core.signal.pulse` | Gaussian pulses and spectra | UFM `src/pulse.py` |
| `undt_core.propagation` | travel times, ray geometry, directivity, spreading, attenuation | UFM `src/propagation.py` |
| `undt_core.forward` | M0 point reflector, M0 physics ladder, M1 circle, M2 elastic SDH, plate ray model, pulse calibration | UFM `src/models/*`, `src/calibration.py` |
| `undt_core.forward.toy`, `.measurement` | toy BristolFE-style crack library and noisy measurements | rul `synthetic/*` |
| `undt_core.scattering` | exact plane-strain elastic SDH scattering; `fe_farfield`: far-field projection of local FE models (L and T modes, optional per-direction mesh-dispersion correction fitted from the point-force test), `SMatrixTable` (L-L S-matrix storage and interpolation); `smatrix360`: `SMatrix360` full-circle four-mode S-matrices (periodic interpolation, rotation, HDF5, arim conventions; see `docs/smatrix360.md`); `fe_smatrix360`: build them from local FE L/T plane-wave runs (`docs/fe_smatrix360.md`); accuracy warnings (`SMatrixAccuracyWarning`); `library`: external defect library on disk (tables once, views per orientation, `index.csv`; `docs/library.md`) | UFM `src/scattering/*`; `fe_farfield` new (weld-experiment Model B) |
| `undt_core.forward.contact_smatrix` | hybrid FMC: analytical half-space contact-array propagation (Miller-Pursey) x S-matrix ("Model B"); `PlacedSMatrix` places a full-circle library table at any position and orientation; `focal_sample_operator` predicts BRAIN's S-matrix extraction for matching; see `docs/model_b_smatrix_fmc.md` | new (weld-experiment Model B) |
| `undt_core.imaging.tfm` | TFM (delay-and-sum, BRAIN-style Hilbert); `tfm_image_delays` for arbitrary (e.g. ray-traced) delay tables | rul `imaging/tfm.py` (= UFM `src/imaging/tfm.py`) |
| `undt_core.imaging.smatrix` | BRAIN 2D S-matrix (orig method) and HWHM sizing; `smatrix_from_focal_samples` (corrections + sub-apertures on given focal samples) | rul `imaging/smatrix.py` (= Peng `fmc_tools/smatrix.py`) |
| `undt_core.anisotropy` | transversely isotropic Christoffel phase/group velocities, Ogilvy weld grain map on cells, random-network graph ray tracing (Nowers 2014/2016: Eq. 9 edge cost, Dijkstra, J-node angles); with `forward.contact_smatrix.synthesize_ray_fmc` (Nowers Eq. 15); see `docs/anisotropy_raytracing.md` | new (weld-experiment Steps 6-5) |
| `undt_core.imaging.sizing` | BRAIN -6 dB rectangle sizing (min area / max length), FWHM along an axis, tip-to-tip; see `docs/sizing.md` | BRAIN `fn_2d_sizing_wrapper.m` port; FWHM, tip-to-tip new |
| `undt_core.inversion` | Bayesian grid inversion, Gaussian error models, observation preprocessing, S-matrix features | rul `inversion/*` |
| `undt_core.io.bristolfe` | BristolFE forward-library schema and loaders | rul `io/bristolfe.py` |
| `undt_core.io.real_fmc` | BRAIN `exp_data` → unique-pair `RealFMC`; pilot BristolFE candidates | rul `io/real_fmc.py` |
| `undt_core.io.repeat_scans` | repeat acquisitions → mean / variance | rul `io/repeat_scans.py` |
| `undt_core.io.brain_expdata` | BRAIN `exp_data` → `FMCData` with full array metadata | UFM `src/data_loader.py` |
| `undt_core.io.brain_hmc` | BRAIN half-matrix → full cube, time-zero fitting | UFM `src/experiment_io.py` |
| `undt_core.external` | where BristolFE / BRAIN / ARIM live; `matlab_addpath()`, `import_arim()` | new (paths only) |
| `undt_core.utils.validation` | argument checks, log-weight normalisation | rul `utils/validation.py` |
| `matlab/` | `export_forward_library.m`, `export_brain_smatrix.m`, `extract_fig_tfm.m` | rul `matlab/` |
| `matlab/bristolfe/` | `undt_fe_mesh_2d_cracked.m` (CPE3 mesh with straight cracks on constrained edges, cracked + intact), `undt_fe_surface_array_weights.m` (array node sets, face weights), `undt_fe_run_fmc.m` (resumable per-transmitter FMC), `undt_fe_commutator.m` (discrete Huygens commutator for incident-field injection and far-field projection), `undt_fe_run_plane_wave_scattering.m` (resumable local plane-wave scattering runs, incident L or T; optional node map for void models), `undt_fe_mesh_2d_defects.m` (cracks and voids on constrained edges, BristolFE crack/void routines), `undt_fe_local_smatrix.m` (generic local S-matrix model for any defect; `docs/fe_smatrix360.md`) | generalised from BristolFE/cracked specimen FMC generation (weld-experiment) |
| `docs/` | algorithm notes (forward model, propagation physics, TFM, M2 conventions, S-matrix, inversion) | UFM `docs/`, rul per-stage READMEs |

UFM = `PYTHON-rul-pipeline-v0/ultrasonic-forward-model/src`, rul = `PYTHON-rul-pipeline-v0/src/rul_pipeline`.

Conventions: coordinates `(x, z)` in metres with z = depth, array face at z = 0; SI units.

## External software (BristolFE, BRAIN, ARIM)

These are **not** copied here. They stay in `C:\Research\BristolFE`, `C:\Research\brain1`
and `C:\Research\arim-master`. Use them through:

* **BristolFE**: run the simulation in MATLAB, export with `matlab/export_forward_library.m`,
  load in Python with `undt_core.io.load_forward_library`.
* **BRAIN**: load `exp_data` files with `undt_core.io.real_fmc.load_brain_fmc` (or
  `brain_expdata.load_fmc` / `brain_hmc.load_hmc`). Check S-matrix parity with
  `matlab/export_brain_smatrix.m`.
* **ARIM**: `arim = undt_core.external.import_arim()` after `pip install -e C:\Research\arim-master`.
* **Paths**: `undt_core.external.BRISTOLFE_CODE`, `BRAIN_ROOT`, `ARIM_ROOT`, or
  `external.matlab_addpath()` for a MATLAB `addpath(genpath(...))` line. Override with
  the `UNDT_BRISTOLFE`, `UNDT_BRAIN`, `UNDT_ARIM` (or `UNDT_RESEARCH_ROOT`) environment variables.

## Using it from an experiment

```python
from undt_core.array import nominal_array_coordinates
from undt_core.imaging import tfm_image, extract_smatrix, SMatrixParams
from undt_core.io.real_fmc import load_brain_fmc
from undt_core.inversion import invert_grid

fmc = load_brain_fmc("data/raw/scan_01.mat")
img = tfm_image(fmc.to_cube(), fmc.time, fmc.elements, x_grid, z_grid, fmc.velocity)
```

Experiment repos contain only `scripts/`, `configs/`, `data/`, `results/`, `analysis/` (see
`C:\Research\weld-experiment` for the layout). If a script needs a function that would be
useful elsewhere, move it into `undt-core` and import it.

## Backward compatibility

The original files in rul-pipeline, ultrasonic-forward-model and Peng `fmc_tools/smatrix.py`
are now 3-line aliases (`sys.modules[__name__] = undt_core....`). Old imports such as
`rul_pipeline.imaging.smatrix` or `src.propagation` return the *same module object* as the
`undt_core` one, so existing scripts and tests run unchanged. New code should import
`undt_core` directly. The aliases can be deleted once nothing imports the old names.

## Tests

```powershell
cd C:\Research\undt-core; python -m pytest
```
