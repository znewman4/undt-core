# Hybrid FMC: analytical half-space propagation + FE scattering matrix ("Model B")

Code: `undt_core.forward.contact_smatrix`, `undt_core.scattering.fe_farfield`,
`matlab/bristolfe/undt_fe_commutator.m`, `matlab/bristolfe/undt_fe_run_plane_wave_scattering.m`.
First use and validation: `weld-experiment` Model B (`analysis/model_b_hybrid.md`).

## Conventions

* 2D plane strain, isotropic, coordinates `(x, z)` with `z` = depth; BristolFE uses `y = -z`.
* Time dependence `exp(-i omega t)`. Spectra are `X(omega) = sum x(t) exp(+i omega t) dt`
  (`physics_dft`), the complex conjugate of NumPy's FFT at positive frequency. The synthesis
  converts with `F_numpy = P_numpy * conj(H_physics)`.
* Ray angle `theta` of an element: angle of the ray from the element to the flaw centre,
  measured from `+z` towards `+x`. `S(theta_tx, theta_rx)` uses it on both axes, so pulse-echo
  is the diagonal and reciprocity is `S = S^T`.
* S-matrix: incident plane wave `d exp(i k_L d.(x - x_c))` (unit displacement amplitude along
  `d = (sin theta_tx, cos theta_tx)`), scattered L far field
  `S sqrt(lambda_L / r) exp(i k_L r)` along the outgoing direction `s = -(sin theta_rx, cos theta_rx)`.
* Transducer: a uniform normal traction of total force `P` (N/m) over a strip of width `w`
  transmits; the face-averaged normal displacement (positive into the solid) is received.
  This is BristolFE's `undt_fe_surface_array_weights` model.

## Forward model

    F_ij = P K0 D(t_i) D(t_j) s_i s_j lambda / sqrt(r_i r_j) exp(i k (r_i + r_j)) S(t_i, t_j)
    K0   = -i kappa^2 exp(-i pi/4) / (pi mu),   kappa = c_L / c_S,   s = sinc(k w sin t / 2)
    D(t) = cos t (kappa^2 - 2 sin^2 t) / [(kappa^2 - 2 sin^2 t)^2 + 4 sin^2 t cos t sqrt(kappa^2 - sin^2 t)]

* **Transmission.** The Fourier-transform solution of a normal line load on a half-space, by
  stationary phase, gives the L far field
  `u_r = P i D s sqrt(lambda/r) exp(i(k r - pi/4)) / (2 pi mu)` (2D Miller-Pursey). Check: at
  `theta = 0` it is twice the full-space line-force field (free-surface doubling).
* **Reception** follows by reciprocity. An incoming L plane wave of amplitude `A` gives
  `-2 kappa^2 D s A`. A unit test checks this against the direct free-surface reflection
  solution (`tests/test_contact_smatrix.py`).
* **Neglected:** all other boundaries (back wall, etc.), S-wave modes, flaw-surface multiple
  interactions, and wavefront curvature over the flaw (plane-wave incidence at `x_c`). For a
  4 mm crack 38 mm away the curvature is up to 0.04 mm per leg (5 deg at 2 MHz).

## FE scattering matrix (local model)

The isolated defect sits in a small FE domain with absorbing layers on all sides.

* **Incident-field injection.** For a node mask `W` (a disc enclosing the defect) the
  commutator `C = K W - W K` is non-zero only on the two node rings straddling the mask edge.
  Forces `C U(t)` for an analytical plane wave `U` make the FE field equal `W U`: the incident
  wave inside, nothing outside, up to the discrete residual of `U` (numerical dispersion).
  Only `K` appears because BristolFE's explicit solver uses a lumped (diagonal) mass, which
  commutes with `W`. The mask must not cross damped elements, cracks or free surfaces.
* **Timing.** BristolFE's explicit update `u_n = A f_n + B u_{n-1} + D u_{n-2}` is
  `M u''(t_{n-1}) + K u(t_{n-1}) = f(t_n)`. The response therefore leads the force history
  by one time step, so the injection uses `C U(t_{n-1})` at step `n`.
* **Scattered field.** Cracked model minus intact model with identical forcing. They share
  every node except the crack faces (`undt_fe_mesh_2d_cracked`).
* **Far-field projection** (discrete reciprocity, Velichko and Wilcox 2011 in matrix form).
  For a monitor mask with commutator `C_m` and sources inside it, `(C_m U)^T u = U^T f` for any
  free-field `U`. With `U = -s exp(-i k s.x)`, the far-field amplitude is
  `A(s) = -exp(i pi/4) / (4 pi rho c_L^2) (C_m U)^T u`.
  Then `S = A / G_inc(omega)`, with `G_inc` the spectrum of the incident pulse at `x_c`.

### Checks built into the pipeline
1. **Point force** at the centre of the intact local model, projected and compared with the
   analytical line-force far field `exp(i pi/4) (e.s) F / (4 pi rho c_L^2)`.
2. **Incident field** at the origin node against the analytical plane wave.
3. **Two monitor contours:** S must not depend on the contour.
4. **Reciprocity:** `S = S^T`.
5. **Decay:** the scattered field has decayed before the end of the record.
6. **Mesh convergence:** two element sizes.

### Shear (T) projection (`farfield_s_amplitude`, `point_force_farfield_s`, `transverse_dirs`)

The far field of an infinite isotropic solid separates into an L part (polarisation $\hat{\mathbf s}$,
speed $c_L$) and a T part (polarisation $\hat{\mathbf t} \perp \hat{\mathbf s}$, speed $c_S$). The 2D Green's tensor
in the far field is

$$
G_{ij}(\mathbf x) \simeq \frac{e^{i\pi/4}}{4\pi\rho}\left[\frac{\hat s_i\hat s_j}{c_L^2}\sqrt{\frac{\lambda_L}{r}}e^{ik_Lr}
+ \frac{\hat t_i\hat t_j}{c_S^2}\sqrt{\frac{\lambda_S}{r}}e^{ik_Sr}\right],
$$

so a line force $F\mathbf e$ at $\mathbf x_0$ radiates mode $q$ with amplitude

$$
A_q(\hat{\mathbf s}) = \frac{e^{i\pi/4}}{4\pi\rho c_q^2}\,(\hat{\mathbf p}_q\cdot\mathbf e)\,F\,e^{-ik_q\hat{\mathbf s}\cdot\mathbf x_0},
\qquad \hat{\mathbf p}_L = \hat{\mathbf s},\ \hat{\mathbf p}_T = \hat{\mathbf t}.
$$

This is `point_force_farfield`. The general projection `farfield_amplitude` applies the same
reciprocity identity with the receiving field $U = -\hat{\mathbf p}_q e^{-ik_q\hat{\mathbf s}\cdot\mathbf x}$:

$$
A_q(\hat{\mathbf s}) = -\frac{e^{i\pi/4}}{4\pi\rho c_q^2}\,(C_m U)^{\mathsf T}u .
$$

The L case is the original formula; `farfield_l_amplitude` is now a thin wrapper and gives the
same results as before.

**Sign convention for T.** $\hat{\mathbf t} = (-\hat s_z, \hat s_x)$. If $\hat{\mathbf s}$ has polar angle $\alpha$,
measured from $+x$ towards $+z$, then $\hat{\mathbf t}$ is $\hat{\mathbf s}$ rotated by $+90°$ in the same sense.
This fixes the sign of every LT and TL entry. It is to be confirmed against arim's T convention
when the four-mode tables are compared (Step 3a.4).

### Mesh-dispersion correction of the projection (`eps=`, `fit_projection_dispersion`)

**Problem.** The receiving field $U$ uses the continuum wavenumber $\omega/c$. The FE wave
travelling from the scatterer to the contour has the mesh's wavenumber, which differs slightly
and depends on direction on the structured triangular mesh. The projected amplitude then picks
up a phase error that grows with contour radius, frequency and $kh$.

Measured with the point-force test on the weld-experiment local models (radii 5 and 6 mm), as the
largest phase error over 1–3 MHz:

| | L, h = 0.10 mm | T, h = 0.10 mm | L, h = 0.05 mm | T, h = 0.05 mm |
|---|---|---|---|---|
| Uncorrected | 7.4° | **80.9°** | 1.8° | 23.0° |
| Corrected (held-out contour and force) | 2.2° | 2.7° | 0.4° | 0.9° |

The T error has a 180° periodic dependence on direction, with its maximum along one family of
element diagonals. It is about 4× smaller at half the element size ($\propto h^2$). This is the
signature of anisotropic numerical dispersion. Shear waves are 1.84× shorter than L waves, which
is why they suffer much more. A single isotropic $\varepsilon$ fits L but not T (81° → 55°).

**Model.** For each outgoing direction $\hat{\mathbf s}$,

$$
k_\text{FE}(f, \hat{\mathbf s}) = \frac{2\pi f}{c_q}\left(1 + \varepsilon_q(\hat{\mathbf s})\left(\frac{f}{f_\text{ref}}\right)^2\right), \qquad f_\text{ref} = 2\ \text{MHz},
$$

the same leading-order $(kh)^2$ form as Model B's propagation dispersion, $\varepsilon(\theta)$. $k_\text{FE}$
replaces $k_q$ in the exponent of $U$. The amplitude prefactor keeps the continuum $c_q$.

**Fit.** `fit_projection_dispersion` fits $\varepsilon_q(\hat{\mathbf s})$, one direction at a time, from the
point-force test that every local run performs. It uses the force component with the larger
projection on $\hat{\mathbf p}_q$, and minimises the largest phase error of
$A_q^\text{FE}/A_q^\text{analytical}$ over the band, with a bounded search in $[-0.05, 0.05]$.

The fit is made on contour 0 and checked on contour 1 and on the other force direction, which
are held out (table above). Measured ranges:
- h = 0.10 mm: $\varepsilon_L \in [0.07, 0.31]\,\%$, $\varepsilon_T \in [-1.74, 0.67]\,\%$;
- h = 0.05 mm: $\varepsilon_L \in [0.03, 0.08]\,\%$, $\varepsilon_T \in [-0.49, 0.17]\,\%$.

**Incident normalisation.** The injected incident wave also travels through the mesh, from the
loading contour to the reference point. Dividing by the incident spectrum **measured** at the
origin node of the intact model, $G_\text{FE}(\omega, \hat{\mathbf d}) = (\hat{\mathbf d}\cdot\mathbf u_\text{intact}(\mathbf x_0))\,e^{-ik\hat{\mathbf d}\cdot\mathbf x_0}$,
instead of the analytical $G_\text{inc}$, removes that error at the reference point. At h = 0.10 mm
the correction is up to 4.2° (L).

**Effect on the L-L crack table, against Bristol's analytical solution** (arim
`crack_2d_scat`, 20 nodes per wavelength; weld-experiment validation 04). Whole-matrix relative
difference / global phase:

| | 1 MHz | 2 MHz | 3 MHz |
|---|---|---|---|
| h = 0.10 mm, uncorrected | −26.2 dB / +1.9° | −21.7 / +3.4° | −15.8 / +8.6° |
| h = 0.10 mm, both corrections | −26.8 / +1.6° | −24.3 / +1.2° | −24.8 / +1.1° |
| h = 0.05 mm, both corrections | −26.7 / +1.9° | −27.4 / +1.4° | −26.3 / +1.5° |

With both corrections, the h = 0.10 mm table is as close to the analytical reference as the
h = 0.05 mm one. The remaining 1–1.5° is within arim's own discretisation spread.

**When to use which.**
- **Physical S-matrices** (defect library, comparison with analytical or experimental data): use both corrections.
- **FE-matched S-matrices** (Model B "B_fe", reproducing a full FE model on the same mesh): leave them off. The full FE model has the same dispersion, so the uncorrected table is the like-for-like one.

## Using a table
`SMatrixTable(freqs, angles, s[f, tx, rx], centre_xz, c_l)`. `interpolate` is cubic (or
linear) in angle, linear in frequency, and zero outside the frequency range. Save and load
with HDF5. To move a flaw without changing its orientation (e.g. along a planar fusion face),
replace `centre_xz`.

## Synthesis from a full-circle table (`PlacedSMatrix`)

`synthesize_contact_fmc` needs from its `table` only `freqs`, `centre_xz` and `interpolate(theta_tx, theta_rx, freqs)`,
the S-matrix at element ray angles $\theta$ (from $+z$ towards $+x$, element to flaw). `PlacedSMatrix(table360,
centre_xz, orientation_deg, mode="LL")` provides them for any `SMatrix360` placed in the specimen.

The direction from the flaw to an element whose ray angle is $\theta$ is $-(\sin\theta, \cos\theta)$, with polar angle

$$
p(\theta) = \operatorname{wrap}\!\left(\tfrac{3\pi}{2} - \theta\right)
\qquad(\texttt{ray\_to\_polar}).
$$

For a transmitter this is $\varphi_\text{in}$ (the wave comes from it). For a receiver it is $\varphi_\text{out}$. With the
defect-frame table and orientation $\psi$ (`docs/library.md`), $\rho = \psi - \pi/2$:

$$
S(\theta_t, \theta_r, f) = S^{\text{defect}}_\text{mode}\!\left(p(\theta_t) - \rho,\ p(\theta_r) - \rho,\ f\right).
$$

This equals `table.rotated(rho)` queried at $(p(\theta_t), p(\theta_r))$, but it evaluates the periodic spline of the
stored table directly (no copy). For `orientation_deg=None` the table is used as stored, e.g. a specimen-frame table.

**Equivalence with the element-angle table.** For the FE-matched baseline table in the specimen frame, the old
`SMatrixTable[f, tx, rx]` equals `s["LL"][f, j(θ_rx), i(θ_tx)]` with the same $p$ (`docs/fe_smatrix360.md`, "Angle
bookkeeping"). The two give the same FMC up to the angular interpolation: weld-experiment script 19 checks this
(validation 08).

Only `mode="LL"` is meaningful in `synthesize_contact_fmc`, whose directivities and wavenumbers are for L waves on
both legs. Mode-converted views need T-wave transducer terms (plan Step 3c), which come later (decision D8).

## Predicted S-matrix extraction (`focal_sample_operator`)

Characterising a defect by S-matrix matching compares the S-matrix extracted from data by BRAIN's sub-aperture
method (`undt_core.imaging.smatrix`) with the same extraction applied to the prediction of each library
candidate. Simulating a full FMC per candidate and extracting from it is too slow for hundreds of candidates.
The extraction of a Model B FMC can instead be written in closed form.

**Synthesis.** The trace of pair $(i, j)$ has spectrum (NumPy convention, $e^{+i\omega t}$ in the inverse transform)

$$
\hat x_{ij}(f) = \hat p(f)\, e^{i2\pi f t_\text{adv}}\ \overline{H_{ij}(f)\, S(\theta_i, \theta_j, f)},
$$

where $\hat p(f) = \sum_m p_m e^{-i2\pi f (t_m - t_0)}\Delta t$ is the force spectrum and $H_{ij}$ is `contact_propagation_factor`
(physics convention, hence the conjugate), referenced to the flaw centre.

**BRAIN's sampling step.** The trace is filtered with BRAIN's one-sided Gaussian $W$ (FFT, multiply, inverse FFT), giving a
complex trace, which is sampled at the two-way time $t_{ij} = (d_i + d_j)/c$ after the time origin $t_z$ of the image. Here $d_i$ is the
distance from element $i$ to the focal point. For a record with no wrap-around this is

$$
q_{ij} = \int_0^\infty W(f)\,\hat x_{ij}(f)\, e^{i2\pi f (t_{ij} + t_z - t_0)}\,df
\;\approx\; \sum_k \underbrace{\Delta f\, W(f_k)\,\hat p(f_k)\, e^{i2\pi f_k t_\text{adv}}\,\overline{H_{ij}(f_k)}\, e^{i2\pi f_k (t_{ij} + t_z - t_0)}}_{A_{kij}}\ \overline{S(\theta_i, \theta_j, f_k)} .
$$

**Filter frequencies.** BRAIN labels FFT bin $k$ of an $n$-sample record with frequency $k/((n-1)\Delta t)$, whereas its true
frequency is $k/(n\Delta t)$. `brain_filter_at` therefore evaluates the window at the label $f\,n/(n-1)$ of each true $f$.

**Candidate centre.** The candidate defect is centred on the focal point, so the propagation phase in $H$ and the
sampling phase cancel apart from $S$'s own phase.

**Using it.** The operator $A$ depends only on the array, the focal point, the pulse and the material, so it is
computed once and applied to every candidate table and orientation:
- `einsum("kij,...kij->...ij", A, conj(S))` gives the samples;
- `undt_core.imaging.smatrix.smatrix_from_focal_samples` applies BRAIN's propagation and directivity corrections and
  the sub-aperture sums.

Element subsets are sub-blocks of $A$.

**Check** (`tests/test_contact_smatrix360.py`). A full FMC was synthesised from a placed table and extracted by BRAIN in the
time domain (16 elements, 2 MHz, 5-cycle pulse, $\Delta f$ = 25 kHz). It agrees with the operator prediction to
**−45.5 dB** (whole-matrix relative difference). The residual is BRAIN's linear time interpolation and the frequency Riemann sum.
