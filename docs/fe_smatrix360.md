# Full-circle, four-mode S-matrices from local FE runs (`fe_smatrix360`)

Code:
- `undt_core.scattering.fe_smatrix360`: `assemble_incident_mode`, `build_smatrix360`, `fit_dispersion`, `incident_phi_in`, `LocalSetup`;
- `undt_core.scattering.fe_farfield`: L and T projection, dispersion correction;
- `matlab/bristolfe/undt_fe_run_plane_wave_scattering.m`, which takes a `mode` argument, `'L'` or `'T'`.

Storage: `undt_core.scattering.smatrix360.SMatrix360` (`docs/smatrix360.md`).
Projection theory: `docs/model_b_smatrix_fmc.md` (sections "Shear (T) projection" and "Mesh-dispersion correction").
First use: weld-experiment `scripts/15_build_smatrix360.py` (Step 3a).

## Provenance: what comes from Bristol software and what is ours (recorded 2026-11-09)

| Part | Source | Changed? |
|---|---|---|
| FE solver: explicit time-domain stepping, CPE3 elements, isotropic material, absorbing layers (`fn_FE_entry_point`, `fn_2d_el_types`, `fn_matl_isotropic_solid_defined_by_velocities`, `fn_2d_add_absorbing_layer`, `fn_optimum_absorbing_bdry_properties`) | BristolFE `code/` | **unchanged**, called as is |
| Crack = zero-thickness cut with duplicated face nodes (`fn_2d_add_crack`); voids (`fn_2d_add_inclusion_or_void`) | BristolFE `code/` | **unchanged**. Wrapped by our meshers (`undt_fe_mesh_2d_cracked.m`, `undt_fe_mesh_2d_defects.m`), which (i) make a regular triangulation with the crack as constrained edges, so the crack is exactly straight, and (ii) keep the intact and cracked models' node numbering identical, so that their difference is the scattered field |
| Incident plane-wave injection (discrete Huygens commutator $C = KW - WK$) and far-field projection (discrete reciprocity) | **Method:** Velichko & Wilcox (2011, equivalent sources), in matrix form. **Code:** ours (`undt_fe_commutator.m`, `undt_fe_run_plane_wave_scattering.m`, `undt_core.scattering.fe_farfield`) | written from the paper, not taken from Bristol code |
| T-wave injection and projection; per-direction mesh-dispersion correction; measured incident normalisation; 360° four-mode assembly, angle bookkeeping and checks | ours (this document, `docs/model_b_smatrix_fmc.md`) | new |
| Conventions: angles (`make_angles`), mode keys, `[k, out, in]` layout, $\sqrt{\lambda/r}$ normalisation, T polarisation | arim (`arim.scat`) | adopted unchanged |
| Analytical references for validation: `crack_2d_scat`, `sdh_2d_scat` | arim | used as is. In our convention `sdh_2d_scat` needs mirrored angles and a negated TT (`docs/smatrix360.md`). `crack_2d_scat` is not converged for small cracks or shear modes below about −20 dB |
| S-matrix **extraction from array FMC data**, used for matching and sizing, not for building tables | BRAIN `Analysis/fn_2d_smatrix_orig_method_wrapper.m` | ported to Python (`undt_core.imaging.smatrix`, `brain_compat=True` reproduces BRAIN exactly) |

**Bristol S-matrix code that was not used.**
- BristolFE `development/embedded_2d_smatrix.m` (with `mod_2d_embedded_smatrix.m` and `fn_run_main_s_matrix_model.m`) is Bristol's own S-matrix-by-FE script. Its header calls it "work in progress" (note dated 30/6/26).
  - It has the same basic idea: subtract a defect-free run, then project the scattered field to each direction by reciprocity.
  - Its notes say the projection step "is not yet done", and that it would use the sub-domain code.
- Our pipeline was developed independently and does not call or copy it. Once it is finished, it would be a natural cross-check for these tables.
- The `cracked specimen FMC generation/` scripts in the BristolFE folder (e.g. `local_sbc_smatrix.m`) are also not used.

## What is computed

There is one set of local FE runs for each incident mode $p \in \{L, T\}$, one run per incident angle
on the full circle. Each run gives the scattered field (cracked model minus intact model) on the
monitor-contour supports. It is projected onto **both** scattered modes $q \in \{L, T\}$. L incidence
therefore gives $S_{LL}$ and $S_{LT}$, and T incidence gives $S_{TL}$ and $S_{TT}$:

$$
S_{pq}(\varphi_\text{in}, \varphi_\text{out}, \omega) = \frac{A_{pq}(\hat{\mathbf s}(\varphi_\text{out}), \omega)}{G_p(\omega, \varphi_\text{in})},
$$

with these terms:
- $A_{pq}$ is the far-field amplitude of mode $q$ (`farfield_amplitude`: polarisation $\hat{\mathbf p}_q$, speed $c_q$, optional per-direction dispersion $\varepsilon_q$).
- $G_p$ is the displacement spectrum of the incident wave along its polarisation $\hat{\mathbf p}_p$ at the reference point (the origin).

## Incident plane waves (MATLAB runner)

Incident propagation angle $\theta$ is measured from $+z$ towards $+x$, so $\hat{\mathbf d} = (\sin\theta, \cos\theta)$.
The analytical incident displacement injected through the Huygens commutator is

$$
\mathbf u_\text{inc}(\mathbf x, t) = \hat{\mathbf p}_p\, g\!\left(t - t_c - \hat{\mathbf d}\cdot\mathbf x / c_p\right),
\qquad \hat{\mathbf p}_L = \hat{\mathbf d},\quad \hat{\mathbf p}_T = (-d_z, d_x),
$$

where $g$ is the Hann-windowed toneburst. $\hat{\mathbf p}_T$ is $\hat{\mathbf d}$ rotated by $+90°$ in the angle sense from $+x$
towards $+z$. This is the same convention as `fe_farfield.transverse_dirs`, so injection and
projection agree.

In FE coordinates $(x, y = -z)$, $\hat{\mathbf p}_T = (-\cos\theta, -\sin\theta)$.

The crossing time is $t_c = (R_\text{load} + 4h)/c_p + n_\text{cyc}/(2f_0)$, so the pulse starts outside the
loading mask for either mode.

## Reference polarisation of the incident wave (sign of TL and TT)

The S-matrix is defined for a unit incident wave of a stated polarisation. arim's convention, which
we follow, defines every T polarisation from the scatterer's point of view: $\hat{\mathbf t}(\varphi)$ of the
direction $\varphi$ concerned. For the incident wave that direction is $\varphi_\text{in}$, the direction it comes
**from**, so the reference polarisation is

$$
\hat{\mathbf p}_T^\text{ref} = \hat{\mathbf t}(-\hat{\mathbf d}) = -\hat{\mathbf t}(\hat{\mathbf d}).
$$

The runner injects $+\hat{\mathbf t}(\hat{\mathbf d})$, so the builder takes $G_T$ along $\hat{\mathbf p}_T^\text{ref}$:
- measured: $\hat{\mathbf p}_T^\text{ref}\cdot\mathbf u$;
- analytical: $-\hat g$.

This flips the sign of $S_{TL}$ and $S_{TT}$. The scattered T polarisation is
$\hat{\mathbf t}(\varphi_\text{out})$ by construction.

**How the convention was established.** Without this sign, the FE $S_{TL}$ and $S_{TT}$ differed from arim's
by exactly 6.02 dB at 178°, i.e. $S_\text{FE} = -S_\text{arim}$ (weld-experiment validation 06). With it,
they agree in sign and phase.

## Angle bookkeeping

The table uses arim's convention (`docs/smatrix360.md`):
- $\varphi_\text{in}$ is the direction the incident wave comes from;
- $\varphi_\text{out}$ is the direction to the receiver;
- both are polar angles measured from $+x$ towards $+z$.

For a run at propagation angle $\theta$,

$$
\varphi_\text{in} = \operatorname{wrap}\!\left(\tfrac{3\pi}{2} - \theta\right)
\quad\text{(the polar angle of } -\hat{\mathbf d} = (-\sin\theta, -\cos\theta)\text{)}.
$$

With $\theta = 0°, 2°, \dots, 358°$, the $\varphi_\text{in}$ fall exactly on `make_angles(180)`, once each.
The builder checks this and refuses incomplete or off-grid sets.

Outgoing directions are the grid itself, $\hat{\mathbf s}_j = (\cos\varphi_j, \sin\varphi_j)$.

**The old element-angle table maps onto this.** `SMatrixTable[f, tx, rx]` at element ray angles
$\theta_{tx}, \theta_{rx}$ equals `s["LL"][f, j(θ_rx), i(θ_tx)]` with $i(\theta) = j(\theta)$ = the grid index of
$\operatorname{wrap}(3\pi/2 - \theta)$. A receiver at ray angle $\theta_{rx}$ is reached along $\hat{\mathbf s} = -(\sin\theta_{rx}, \cos\theta_{rx})$,
which has the same polar angle formula.

## Incident normalisation

$G_p$ is taken in one of two ways:
- **Analytical** (`measured_incident=False`): the toneburst spectrum $\hat g(\omega)e^{i\omega t_c}$ (`hann_toneburst_spectrum`).
- **Measured** (`measured_incident=True`, used for physical tables): from the intact model's record at the origin node $\mathbf x_0$,

$$
G_p(\omega, \theta) = \mathcal F\!\left[\hat{\mathbf p}_p\cdot\mathbf u_\text{intact}(\mathbf x_0, t)\right]\, e^{-ik_p\hat{\mathbf d}\cdot\mathbf x_0},
$$

The phase factor moves the measurement from the node $\mathbf x_0$, within one element of the
origin, to the reference point. Here $\mathcal F$ is the physics-convention DFT (`physics_dft`), and the
components are converted to the FE frame with $u_z = -u_y$.

The measured version removes the mesh dispersion the incident wave picks up between the loading contour
and the reference point. The ratio measured/analytical is reported as a diagnostic.

## Mesh-dispersion correction

`fit_dispersion` fits $\varepsilon_L(\hat{\mathbf s})$ and $\varepsilon_T(\hat{\mathbf s})$ on the table's outgoing directions. It uses
the setup's point-force test on contour 0 (`fe_farfield.fit_projection_dispersion`).
`assemble_incident_mode(..., eps=...)` applies the correction to every projection. The model,
evidence and held-out checks are in `docs/model_b_smatrix_fmc.md`.

## Variants

| Variant | Projection | Normalisation | Use |
|---|---|---|---|
| Physical | $\varepsilon_q(\hat{\mathbf s})$-corrected | measured $G_p$ | defect library; comparison with analytical or experimental data |
| FE-matched | uncorrected | analytical $G_p$ | reproducing a full FE model on the same mesh (Model B "B_fe") |

## Implementation notes

- **Memory.** Each run is reduced straight away to its commutator moments $\mathbf v = C_m^{\mathsf T}\hat{\mathbf u}$, restricted to the commutator's support (about 1,000 of 2,986 recorded DoFs for the weld crack). These are stored as complex64 `(n_supp, N, n_f)` for each contour. The projection then runs once per frequency for all incident angles: one $(N \times n_\text{supp})$ kernel times $(n_\text{supp} \times N)$ moments.
- **Column order.** Runs may arrive in any $\theta$ order. Each is placed in the column of its $\varphi_\text{in}$.
- **Diagnostics returned:**
  - the incident ratio measured/analytical, per angle and frequency;
  - the scattered-field tail level (RMS over the last 2 µs relative to the peak, per run), over the monitor-contour supports only. Before 2026-11-07 every recorded DoF was used, including the origin node, which lies inside a void for void entries.
  - the $\varphi_\text{in}$ grid.

## Checks a table must pass

They are run by weld-experiment `scripts/15_build_smatrix360.py` and reported in its JSON.

1. **Point-force projection** on the held-out contour, L and T, with and without $\varepsilon$.
2. **Incident field** measured/analytical, L and T.
3. **Contour independence**, 5 mm vs 6 mm, all four modes.
4. **Reciprocity:**
   - $S_{LL} = S_{LL}^{\mathsf T}$ and $S_{TT} = S_{TT}^{\mathsf T}$ (in the `[out, in]` layout, swapping in and out);
   - $S_{LT}(a, b) = -(c_L/c_T)^2\, S_{TL}(b, a)$.

   **Derivation of the mode-pair relation.** It follows from the symmetry of the Green's tensor,
   $G_{ij}(\mathbf x, \mathbf y) = G_{ji}(\mathbf y, \mathbf x)$. A distant line force $F\mathbf e$ launches mode $p$ at the scatterer
   with amplitude $\propto (\hat{\mathbf p}_p\cdot\mathbf e)/c_p^2$ (`point_force_farfield`). Exchanging source and receiver then
   gives $S_{pq}(a,b)/c_p^2 = S_{qp}(b,a)/c_q^2$. The minus sign arises because the reversed T wave has
   polarisation $\hat{\mathbf t}(-\hat{\mathbf s}) = -\hat{\mathbf t}(\hat{\mathbf s})$.

   arim's analytical crack and SDH S-matrices satisfy this relation to $10^{-16}$.
5. **Decay** of the scattered field before the end of the record.
6. **Analytical reference** (straight crack): all four modes against `arim.scat.crack_2d_scat`, in the crack frame.
7. **Regression.** The FE-matched LL table from the 360° runs equals the old ±88° element-angle table from the same mesh.
8. **Mesh spot check** (when a production mesh is used). Rebuild at half the element size and compare the
   physical tables per mode and frequency. With error $\propto h^2$ (confirm it: ε and the residuals of checks 3
   and 4 should fall 4×, i.e. 12 dB), the production table's own error is about
   $\lVert S_h - S_{h/2}\rVert/\lVert S_{h/2}\rVert + 20\log_{10}\tfrac43$. Bands above the agreed level are written into the table
   as accuracy warnings (`SMatrix360.add_accuracy_warning`, `docs/smatrix360.md`).

   **Caution on the analytical reference (check 6).** arim's `crack_2d_scat` is not converged in its own
   `nodes_per_wavelength` at the −20 dB level in the shear modes: −15 dB between npw 20 and 80 for LT and TL. So
   it confirms shape, sign and amplitude, but cannot judge FE accuracy finer than that (weld-experiment
   `analysis/smatrix360_four_mode.md`). For short cracks it is worse. For a 1 mm crack at 1 MHz (about 6 nodes at the default
   npw 20), its LL moves by −2.2 dB between npw 20 and 320, non-monotonically. For circular voids the exact series is the
   reference (see `docs/smatrix360.md`, note on arim).
9. **Optical theorem (energy balance)**, per incident mode with both scattered modes present. The power scattered
   into all directions and modes equals the power removed from the incident wave, which is set by the forward-scattered
   amplitude. In this normalisation ($e^{-i\omega t}$; far field $S\sqrt{\lambda_q/r}\,e^{ik_q r}$; energy flux of a plane wave
   $\propto \rho c\,\omega^2|u|^2$):

   $$
   \sigma_p = \sum_{q\in\{L,T\}} \int_{-\pi}^{\pi} |S_{pq}(\varphi_\text{in}, \varphi)|^2\, \lambda_q \frac{c_q}{c_p}\, d\varphi
   = 2\lambda_p\, \operatorname{Im}\!\left(e^{-i\pi/4}\, s_p\, S_{pp}(\varphi_\text{in}, \varphi_\text{in} + \pi)\right),
   \qquad s_L = 1,\ s_T = -1 .
   $$

   **Why $s_T = -1$.** The extinction is the interference of the incident wave with the forward-scattered wave of the
   same polarisation. The reference polarisation of the incident T wave is $\hat{\mathbf t}(\varphi_\text{in})$. That of the
   forward-scattered T wave is $\hat{\mathbf t}(\varphi_\text{in} + \pi) = -\hat{\mathbf t}(\varphi_\text{in})$, so they are opposite. For L both are along $\hat{\mathbf d}$.

   The phase $e^{-i\pi/4}$ follows from the 2D stationary-phase integral of the interference term. It was confirmed on the L
   incidence of the FE circular void, which agrees with the exact series (weld-experiment `library_build.optical_theorem`).

   **Measured.** Every library entry satisfies it to 1–3 % (median over incident angles, 1–3 MHz) for L and T incidence. This
   check is sensitive to the **sign** of $S_{TT}$, unlike reciprocity, and needs no analytical solution, so it also covers shapes without one.

## Local model for arbitrary defects (`undt_fe_local_smatrix.m`, `undt_fe_mesh_2d_defects.m`)

The baseline crack's runner (weld-experiment `run_smatrix_local.m`) is specific to one crack. The library
needs any combination of straight cracks and voids, so the model is built by two generic MATLAB functions.

**Mesh** (`undt_fe_mesh_2d_defects(bounds, h, defects, el_types)`). The domain is a regular grid of spacing $h$.
1. Every defect boundary becomes a chain of constrained edges:
   - a crack segment $[\mathbf a, \mathbf b]$ is sampled at $\lceil |\mathbf b - \mathbf a|/h\rceil + 1$ points;
   - a void polygon is resampled to $n = \max(8, \lceil P/h\rceil)$ points at equal arc length, where $P$ is the perimeter.
2. Grid points within $0.65\,h$ of a boundary are removed.
3. The Delaunay triangulation honours every constraint, so the defect geometry is represented exactly by element
   edges. For a circle of radius $a$ the polygon is inscribed. Its area is $\tfrac{n}{2\pi}\sin(2\pi/n)$ of the
   circle's: 0.998 at $a = 1$ mm and $h = 0.1$ mm, i.e. an equivalent radius 0.08 % small.

The intact model is that triangulation. The defect model is derived from it with **BristolFE's own routines**:
- voids: `fn_2d_add_inclusion_or_void(mod, el_types, polygon, 0, [])` deletes the elements whose centre is inside the
  polygon and removes the unused nodes, which renumbers the remaining nodes;
- cracks: `fn_2d_add_crack` duplicates the face nodes (traction-free, zero opening).

Elements outside the defects are identical in both models, so subtracting the intact model removes the
incident and geometric arrivals exactly. With cracks only, the mesh is identical to `undt_fe_mesh_2d_cracked`
(checked: same nodes and elements).

**Node map.** `info.node_map(i)` is the defect-model index of intact node $i$, or 0 if the node was inside a void.
`undt_fe_run_plane_wave_scattering` accepts it as `mods.node_map`:
- forcing nodes are mapped and must all exist;
- recorded nodes absent from the defect model, such as the origin node of a centred void, are returned as zero rows.

The measured incident normalisation uses the intact model's record at the origin, so it is unaffected. The
scattered-field decay check uses the monitor-contour rows only.

**Local-model size.** For a defect whose points lie within $R_d$ of its centre, the producer sets (weld-experiment
`configs/defects.yaml`):
- loading radius $R_l = \max(3.5\ \text{mm},\ R_d + 1.5\ \text{mm})$;
- monitor radii $R_l + 1.5$ and $R_l + 2.5$ mm;
- clear half-width $R_l + 4$ mm.

The baseline 4 mm crack gives exactly 3.5 / 5, 6 / 7.5 mm.

**Checks before running** (errors):
- every defect point lies inside $R_l - 2h$;
- loading and monitor DoFs are more than $2h$ from every defect boundary and touch no damped element;
- the monitor rings lie inside the clear region;
- every monitor DoF exists in the defect model.

**Signature.** The run signature includes:
- $h$, $\Delta t$, number of steps and domain size;
- every defect point;
- material, pulse, radii, decimation, mode and angle grid;
- a caller tag (weld-experiment: entry id + hash of the spec).

Resuming with any change is refused.
