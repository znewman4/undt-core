# Imaging (`rul_pipeline.imaging`)

## TFM (`tfm.py`)
`tfm_image`: single-medium L-wave delay-and-sum on a full `(N, N, Nt)` cube. Elements are given
as `(x, z)` with z the depth. `analytic_signal` gives the BRAIN-style Hilbert envelope.

## Scattering matrix (`smatrix.py`)
This is a port of BRAIN's 2D S-matrix "original method" (`ndtatbristol/brain1` @ 439d359,
`Analysis/fn_2d_smatrix_orig_method_wrapper.m`). On the steel-notch data it matches BRAIN to
machine precision (`tests/test_smatrix_parity.py`).

```python
from rul_pipeline.imaging import SMatrixParams, extract_smatrix, find_focal_point, size_from_smatrix
fp, *_ = find_focal_point(real.to_cube(), real.time, real.elements, real.velocity, (-5e-3, 5e-3), (33e-3, 45e-3))
s = extract_smatrix(real.data, real.time, real.elements, fp, real.velocity, SMatrixParams(), pairs=real.pairs)
print(size_from_smatrix(s).summary())
```

How it works:
1. **Filter.** The traces are passed through a one-sided Gaussian band-pass, centred on fc and
   40 dB down at fc·bw/2. BRAIN's frequency axis is `linspace(0, 1, n)·fs`. Because the filter
   is one-sided, the filtered traces and `S` are **complex** even though BRAIN sets
   `hilbert_on = 0`, so `|S|` follows the envelope.
2. **Sampling.** Each pair is linearly sampled at `(|e_tx − p| + |e_rx − p|) / c`, giving `q`.
   Two optional corrections are applied: multiply by `√(d_tx d_rx)`, and divide by
   `cos θ · sinc(w sin θ / λ)` for each element.
3. **Sub-apertures.** `S = aᵀ q a`, where each column of `a` is an `aperture_els`-element
   sliding window. Each window's angle is `φ = atan2(x_p − x_centre, z_p)`, measured from +z
   toward +x, so φ *decreases* along the array.
4. **Sizing.** The HWHM of `|diag S|` is converted to crack length with BRAIN's 100-row table
   (crack length / λ against HWHM). `status` reports `one_sided_*` when a half-max point falls
   outside the aperture's angular range.

`brain_compat=True` is the default and reproduces two BRAIN quirks. `brain_compat=False`
corrects both:
- BRAIN uses only n − N windows, and centres each window half a pitch to the right
  (`(x[j] + x[j+N]) / 2`).
- The table clamps are inverted. An HWHM wider than the table returns 5λ, and a narrower one
  returns 0.05λ.

New extraction methods (e.g. backpropagation) register in `smatrix._METHODS` and are selected
with `SMatrixParams(method=...)`.

**Sampling-rate caveat.** Linear interpolation of a complex 5 MHz signal sampled at 25 MHz can
lose up to about 19 % of the magnitude between samples. This affects BRAIN and the port in the
same way.
