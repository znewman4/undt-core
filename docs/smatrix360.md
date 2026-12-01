# Full-circle, multi-mode 2D scattering matrices (`SMatrix360`)

Code: `undt_core.scattering.smatrix360` (`SMatrix360`, `make_angles`, `wrap_angle`).
Tests: `tests/test_smatrix360.py`.
First use: the weld-experiment defect library and the 360°, four-mode local FE model (Step 3a).

`SMatrix360` is the storage format for the scattering behaviour of one defect. It holds all
incident and scattered directions over the full circle, for each mode pair, at each frequency.

It replaces the L-L-only, ±88° `fe_farfield.SMatrixTable` for every new use. That class is kept
unchanged for the existing Model B scripts.

The conventions are Bristol's `arim.scat` conventions. Tables can therefore be built from arim's
analytical solutions and compared with them directly.

## Conventions

| Item | Convention |
|---|---|
| Modes | `"LL"`, `"LT"`, `"TL"`, `"TT"`: incident mode then scattered mode; `T` = transverse (shear, S) |
| Angle grid | $\varphi_n = -\pi + 2\pi n/N$, $n = 0 \dots N-1$ (`make_angles(N)`, as `arim.scat.make_angles`) |
| Frame | the scatterer's own frame (e.g. measured from a crack's normal); orientation in a specimen is a rotation (below) |
| $\varphi_\text{in}$ | direction the incident wave comes **from** (scatterer → source) |
| $\varphi_\text{out}$ | direction **to** the receiver (scatterer → receiver) |
| Pulse-echo | $\varphi_\text{in} = \varphi_\text{out}$ (the diagonal) |
| Array layout | `s[mode][k, j_out, i_in]` = $S(\varphi_\text{in} = \varphi_i, \varphi_\text{out} = \varphi_j, f_k)$, arim's order. NB `SMatrixTable` is `[f, tx, rx]` |
| Normalisation | a unit-displacement incident plane wave of mode $p$ produces the scattered far field $S_{pq}\sqrt{\lambda_q/r}\,e^{ik_q r}$ of mode $q$ |
| Time dependence | $e^{-i\omega t}$ |

The normalisation is that of Nowers et al. (2016), Eq. (14), with $\alpha = 1/2$. The scattered
amplitude equals the field at one scattered wavelength from the scatterer. weld-experiment's
validation 04 (`analysis/model_b_hybrid.md` §2b) showed that our FE L-L tables and
`arim.scat.crack_2d_scat` share this normalisation and phase convention: no scale factor,
no conjugation.

**Validation on construction** (`__post_init__`):
- the angles must equal `make_angles(N)` to $10^{-9}$ rad, with $N \ge 4$; the endpoint is excluded, which rules out duplicate $\pm\pi$ columns;
- every mode key must be one of the four above;
- every array must have shape `(nf, N, N)`.

Arrays are converted to `complex` and stored in a new dict, so the caller's dict is never modified.

## Periodic interpolation (`interpolate(mode, phi_in, phi_out, freqs=None)`)

**Angles.** Every query angle is first wrapped onto the grid interval:

$$
\operatorname{wrap}(\varphi) = \big((\varphi + \pi) \bmod 2\pi\big) - \pi \in [-\pi, \pi).
$$

The table is then padded periodically by $p = 3$ points on each side of both angle axes
(`np.pad(..., mode="wrap")`). The extended grid is
$[\varphi_{N-p} - 2\pi, \dots, \varphi_{N-1} - 2\pi, \varphi_0, \dots, \varphi_{N-1}, \varphi_0 + 2\pi, \dots, \varphi_{p-1} + 2\pi]$.

A bicubic spline (`scipy.interpolate.RectBivariateSpline`, $k_x = k_y = 3$) is fitted to the
real part and to the imaginary part at each frequency. It is evaluated point by point
(`.ev(phi_out, phi_in)`). With 3 padding points, the spline near $\pm\pi$ is fitted to the true
periodic continuation, so the result is continuous across the seam. A test checks continuity
to $10^{-5}$ and $2\pi$-periodicity to $10^{-12}$. At grid nodes the spline interpolates exactly.

**Fitting cost and cache.** The splines are fitted only at the table frequencies a query needs: all of them
for `freqs=None`, otherwise the two that bracket each requested frequency. Each fit is cached on the table
under (mode, frequency index), so repeated queries, e.g. many candidate orientations in library matching, fit
each spline once. `clear_cache()` is needed only if `s` is modified in place after interpolating. The results are
unchanged by the cache: linear interpolation in frequency between spline values at the bracketing table frequencies
is exactly the previous algorithm, restricted to the frequencies used.

**Note on Bristol's analytical references (arim).** `arim.scat.crack_2d_scat` follows the conventions above. Under them,
`arim.scat.sdh_2d_scat` has its **angles in the opposite sense**. Its LL and TT are unaffected, because a circular cavity is
mirror-symmetric, but its LT and TL change sign. Evaluated at mirrored angles $(-\varphi_\text{in}, -\varphi_\text{out})$ it equals the
independent exact solution `undt_core.scattering.elastic_sdh`, converted to these conventions, to $10^{-15}$ (LL and LT). That
solution also agrees with the FE void tables (weld-experiment `analysis/defect_library.md`).

The mirroring does not fix arim's SDH $S_{TT}$, which is also **negated** relative to these conventions. That is
established by the optical theorem (`docs/fe_smatrix360.md`, check 9). With $\hat{\mathbf t}(\varphi_\text{in})$ as the incident reference,
the forward T amplitude must satisfy $\sigma_T = -2\lambda_T\operatorname{Im}(e^{-i\pi/4}S_{TT})$. The FE crack, the FE void and arim's
crack routine satisfy it; arim's SDH routine satisfies it with the opposite sign.

So in our conventions a circular cavity is `sdh_2d_scat(-phi_in, -phi_out, ...)` with `TT` negated.

`phi_in` and `phi_out` may have any shapes that broadcast together. The result has shape
`(nf, *broadcast_shape)`.

**Frequencies.** If `freqs` is `None`, the table's own frequencies are returned. Otherwise the
values are interpolated linearly between the bracketing table frequencies $f_{j-1} \le f \le f_j$:

$$
S(f) = (1 - w)\,S(f_{j-1}) + w\,S(f_j), \qquad w = \frac{f - f_{j-1}}{f_j - f_{j-1}},
$$

and set to 0 outside $[f_0, f_{K-1}]$. This is the same rule as `SMatrixTable`, so synthesis
band-limiting is unchanged.

**Accuracy and angular sampling.** The far field of a scatterer contained within a radius $R$ of
the reference point is band-limited in angle. Its angular Fourier coefficients of order $|m|$
decay rapidly once $|m| \gtrsim kR$, because $J_m(kR)$ decays for $m > kR$. A grid of $N$ angles
resolves orders $|m| < N/2$. The sampling condition is therefore

$$
N \gtrsim 2\,(k_\text{max} R + m_\text{margin}), \qquad k_\text{max} = 2\pi f_\text{max}/c_S \ \text{for tables with T modes}.
$$

For example, a 4 mm crack ($R = 2$ mm) at $f_\text{max} = 3.7$ MHz has $k_S R \approx 14.8$, so
$N \ge 50$ to 60. Measured interpolation error at random off-grid angles, for arim's 4 mm crack
at 2 MHz (relative to $\max|S|$):

| Grid | LL | LT | TL | TT |
|---|---|---|---|---|
| N = 90 (4°) | 1.7e-5 | 7.0e-5 | 7.3e-5 | 1.5e-4 |
| N = 180 (2°) | 1.1e-6 | 4.5e-6 | 4.0e-6 | 7.9e-6 |

## Rotation (`rotated(phi)`)

A scatterer rotated by $\phi$, positive in the sense of increasing angle, has

$$
S'(\varphi_\text{in}, \varphi_\text{out}) = S(\varphi_\text{in} - \phi,\ \varphi_\text{out} - \phi),
$$

for every mode pair and frequency. The mode pairs do not mix, because L and T are defined
relative to the propagation direction and that rotates with the scatterer.

**Implementation: Fourier shift on both angle axes, as `arim.scat.rotate_matrix`.** Write the
tabulated $S$ as its 2D discrete Fourier series,

$$
S(\varphi_i, \varphi_j) = \sum_{m,n} c_{mn}\, e^{i(m\varphi_i + n\varphi_j)} .
$$

Then

$$
S(\varphi_i - \phi, \varphi_j - \phi) = \sum_{m,n} c_{mn}\, e^{-i(m+n)\phi}\, e^{i(m\varphi_i + n\varphi_j)} .
$$

In code, `np.fft.fftfreq(N, d=2*pi/N)` gives $\nu = m/2\pi$ (cycles per radian), so the phase
factor is $\exp[-2\pi i(\nu_m + \nu_n)\phi]$. It is applied to `fft2` over axes `(1, 2)` and
followed by `ifft2`.

Properties:
- **Exact for whole grid steps.** If $\phi = q\,\Delta\varphi$, the result equals `np.roll(s, (q, q), axis=(1, 2))` (tested to $10^{-10}$).
- **Exact for any $\phi$ when the table is band-limited** ($c_{mn} = 0$ for $|m|$ or $|n| \ge N/2$). The sampling condition above makes this hold in practice. The smooth test function agrees with its exact rotation to $10^{-6}$.
- **Even-$N$ Nyquist caveat.** For even $N$, the Nyquist column ($m = -N/2$) is shifted as if it were $e^{-i(N/2)\phi}$, so a table with significant energy at the Nyquist order picks up an error. This cannot happen when the table meets the sampling condition.
- **Bookkeeping.** `meta["rotation_rad"]` accumulates the applied rotation.
- **Checked against arim.** The result matches `arim.scat.rotate_matrix` to $10^{-10}$ for all four modes of arim's crack.

## Construction from a function (`from_function(func, freqs, n_angles, *, c_l, c_s, modes)`)

`func(phi_in, phi_out, f)` must return a dict `{mode: values}`. This is the call signature of
arim's `Scattering2d` objects and of `crack_2d_scat` / `sdh_2d_scat` once the material is bound.

The grid is built with `np.meshgrid(a, a, indexing="xy")`, so `phi_in[j, i] = a[i]` and
`phi_out[j, i] = a[j]`. That is exactly the `[j_out, i_in]` layout.

This is how analytical Bristol references are tabulated, e.g. for validating FE tables and
building library entries for idealised defects.

## HDF5 format (`save`, `load`)

```
/freqs              (nf,)  float64, Hz
/angles             (N,)   float64, rad (make_angles(N))
/s/<mode>           (nf, N, N) complex64 by default (gzip level 4); complex128 on request
attrs: c_l, c_s, convention (text), format = "undt_core.SMatrix360/1", meta (JSON)
```

`load` refuses files whose `format` attribute is not `undt_core.SMatrix360/1`.

complex64 keeps about 7 significant digits. That is far below every other error source: the FE
tables agree with arim at about −25 dB.

**Size.** One mode at $N = 180$ with 273 frequencies is 70 MB as complex64 before compression.
Library entries should therefore use a frequency grid only as fine as synthesis needs. The record
length sets the required frequency resolution.

## Accuracy warnings (`add_accuracy_warning`, `accuracy_warnings_for`)

A table can carry known accuracy limits, e.g. the bands in which a production FE mesh disagrees with
a finer spot-check mesh by more than an agreed level. Each warning is a record

$$
w = \left(\mathcal M_w,\ [f_{\min}, f_{\max}],\ \text{message},\ \text{extra fields}\right),
\qquad \mathcal M_w \subseteq \{LL, LT, TL, TT\},
$$

stored in the list `meta["accuracy_warnings"]`. Being part of `meta`, it is written to the HDF5
file (JSON attribute) and copied by `rotated`. The constructor deep-copies `meta`, so a rotated or
otherwise derived table never shares the list with its parent.

**When the warning fires.** For a query of mode $m$ at the frequency set $F$ (the requested `freqs`, or
the table's own frequencies if `freqs` is `None`), `interpolate` emits one
`SMatrixAccuracyWarning` (a `UserWarning` subclass) per record with

$$
m \in \mathcal M_w \quad\text{and}\quad \exists f \in F:\ f_{\min} \le f \le f_{\max}.
$$

Warnings never change the returned values. Callers who have accepted a limit can silence it with
`warnings.filterwarnings("ignore", category=SMatrixAccuracyWarning)`. `accuracy_warnings_for(mode,
freqs)` returns the matching records without warning, for reports and library metadata.

**Producers.** weld-experiment `scripts/16_smatrix360_mesh_convergence.py` writes the decision-D2 flags
(production h = 0.10 mm against the 0.05 mm spot check) into the h = 0.10 tables.

## Verification (`tests/test_smatrix360.py`)

| Test | What it checks |
|---|---|
| grid, wrap, construction | `make_angles` matches arim; wrap maps onto $[-\pi,\pi)$; non-standard grids, wrong shapes and unknown modes are rejected; the caller's dict is not modified |
| interpolation at nodes | equals the stored values to $10^{-12}$ |
| interpolation off-grid | smooth periodic test function, error < $10^{-4}$ at $N = 90$ |
| seam and periodicity | continuity across $\pm\pi$; $\varphi + 2\pi k$ gives the same value |
| broadcasting, frequencies | output shapes; linear in frequency inside the table, 0 outside |
| rotation | whole steps equal `np.roll`; rotating by $\phi$ then $-\phi$ is the identity; arbitrary $\phi$ equals the exact rotation of the smooth function |
| HDF5 | lossless round trip at complex128, including meta; rejects foreign files |
| accuracy warnings | emitted only for a flagged mode and an overlapping band (requested or table frequencies); survive `rotated` and HDF5; rotated copies do not share the list; unknown modes rejected |
| arim crack | `from_function` + `rotated` equal `arim.scat.rotate_matrix`; off-grid interpolation equals arim evaluated directly (< $10^{-2}$; measured values in the table above). Skipped if arim is not installed |
