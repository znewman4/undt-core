# Image-based defect sizing (`imaging.sizing`)

Code: `undt_core.imaging.sizing`. S-matrix sizing (HWHM of the S-matrix diagonal) is in `undt_core.imaging.smatrix`
(`size_from_smatrix`, BRAIN port; `imaging_README.md`).

All functions take a linear-amplitude image `img[iz, ix]` on regular grids `x`, `z` (m). Directions are unit vectors
in $(x, z)$, and angles run from $+x$ towards $+z$.

## −6 dB rectangle (`brain_6db_rectangle`), Bristol BRAIN

This ports `Analysis/fn_2d_sizing_wrapper.m` (brain1 @ 439d359, "2D direct image sizing"), excluding the GUI.

1. **Region.** Keep the pixels with $x \in$ `box_x` and $z \in$ `box_z`.
2. **Up-sampling.** Along each axis with fewer than `min_image_pts` (default 200) samples, apply periodic Fourier
   interpolation (MATLAB `interpft`; here `scipy.signal.resample`) to exactly `min_image_pts`. The new grid is
   $x_0 + m\,\Delta x\, n_\text{old}/n_\text{new}$, as in BRAIN.
3. **Threshold.** $\mathcal B = \{\,|I| \ge \max|I|\cdot 10^{-\text{db\_down}/20}\,\}$, with `db_down` = 6 by default. The pixel centres of $\mathcal B$ are
   $\mathbf p_m = (x_m, z_m)$.
4. **Rectangles.** For `ang_pts` (91) angles $a \in [0, \pi/2]$, rotate the points about the coordinate origin,
   $x' = x\cos a + z\sin a$, $z' = -x\sin a + z\cos a$ (BRAIN's `cart2pol`/`pol2cart`). Take the axis-aligned bounding box in the
   rotated frame, with area $(x'_\max - x'_\min)(z'_\max - z'_\min)$ and long side $\max(\cdot,\cdot)$.
5. **Choice.** `min_area` ("Minimise area") keeps the smallest area; `max_length` ("Maximise length") keeps the longest long
   side. The first angle wins ties (strict comparison).
6. **Result** (`fn_plot_result`):
   - length = the longer side;
   - centre = the mean of the four corners;
   - angle = the direction of the first side $\mathbf c_1 - \mathbf c_0$ if it is the longer, otherwise that direction $- \pi/2$.

**Properties.**
- The rectangle passes through pixel centres, so a region $L$ long measures about $L - \Delta$ (one pixel, after up-sampling).
- $a$ covers only $[0, \pi/2]$, which is enough because a rectangle is symmetric under $90°$ rotation. The angle resolution is $90°/(n_a - 1)$ = 1°.

The length is that of the whole −6 dB region. For a specular defect it measures the extent of the
specular reflection along the defect; for a small defect it measures the point-spread function.

## FWHM along the defect axis (`fwhm_along_axis`)

No Bristol implementation exists (searched brain1 and arim). The standard definition is used: the profile
$P(s) = |I|(\mathbf c + s\hat{\mathbf u})$ (bilinear interpolation, $|s| \le$ `half_length`, 2001 samples) is taken
through `centre` along $\hat{\mathbf u}$, and

$$
\text{FWHM} = s_+ - s_-,\qquad P(s_\pm) = \tfrac12 \max P \ (-6.02\ \text{dB}),
$$

over the connected region around the maximum, with both crossings linearly interpolated. The result is `nan` if the region
reaches the end of the profile. This is the classical "6 dB drop" length measured along a line. It differs from the region method above,
which takes the whole thresholded area.

## Tip-to-tip (`tip_to_tip`)

No Bristol implementation exists. On the same profile, the local maxima are ranked by amplitude. The result is the distance between the strongest maximum and the
next one that is at least `min_separation` (1 mm) away and no more than `min_level_db` (−20 dB) below it. If there is no such
second peak the result is `nan`, i.e. the tips are not resolved. This is tip-diffraction sizing done on the image, so it can resolve the two tips only if
they are more than about the lateral resolution apart.

## Choosing the axis and centre

For measured data the true axis is unknown. In the weld study (weld-experiment `scripts/19_configuration_study.py`),
the centre and axis are those of the −6 dB minimum-area rectangle, so every method uses only the image.

## Verification (`tests/test_sizing.py`)

| Test | Checks |
|---|---|
| rectangle, 4 orientations | 4 × 0.4 mm uniform strip: length within 2.5 pixels, axis within 1°, centre within 2 pixels; max-length ≥ min-area |
| up-sampling | the same strip on a grid 8 × coarser, up-sampled to 200 points: length within 8 fine pixels |
| FWHM | Gaussian spot: $2\sigma\sqrt{2\ln 2}$ to 0.01 mm |
| tip-to-tip | two Gaussian lobes 4 mm apart (−6 dB second): separation to 0.02 mm and level to 0.2 dB; a single lobe gives `nan` |
