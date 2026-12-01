# Anisotropic welds: TI velocities, grain maps and graph ray tracing (`undt_core.anisotropy`)

Code:
- `undt_core.anisotropy.christoffel`: `TIStiffness`, `phase_velocity`, `group_velocity`, `RayVelocity`;
- `undt_core.anisotropy.weld_map`: `ogilvy_orientation`, `CellMap`;
- `undt_core.anisotropy.raytrace`: `RayNetwork`, `ray_quantities`;
- `undt_core.forward.contact_smatrix`: `synthesize_ray_fmc`, `polar_to_ray_angle`;
- `undt_core.imaging.tfm`: `tfm_image_delays`.

Sources:
- Nowers, Duxbury, Zhang, Drinkwater (2014), *NDT&E Int.* 61, 58–66: Dijkstra/A* ray tracing, Ogilvy map, network numerics.
- Nowers, Duxbury, Drinkwater (2016), *NDT&E Int.* 79, 98–108: A* in a MINA weld, Eq. 9 edge cost, Eq. 13 angles, Eq. 15
  amplitudes, isotropic-delay imaging and mislocation metrics.

First use: weld-experiment `scripts/20_anisotropic_weld.py`.

## 1. Plane waves in a transversely isotropic solid

Austenitic weld metal is modelled as transversely isotropic (TI), with the grain direction as the symmetry axis
(Voigt index 3; $c_{11} = c_{22}$, $c_{13} = c_{23}$, $c_{44} = c_{55}$, $c_{66} = (c_{11} - c_{12})/2$). For the type-308 constants of Nowers
(Table 1): $c_{11} = 263$, $c_{12} = 98$, $c_{13} = 145$, $c_{33} = 216$, $c_{44} = 129$, $c_{66} = 82.5$ GPa.

**Christoffel equation.** A plane wave $\mathbf u = \mathbf U e^{i(k\,\hat{\mathbf n}\cdot\mathbf x - \omega t)}$ requires

$$
\left(\Gamma_{ik} - \rho v^2\delta_{ik}\right) U_k = 0,\qquad \Gamma_{ik} = c_{ijkl}\, n_j n_l ,
$$

with phase velocity $v = \omega/k$. This is the triclinic form written out in Nowers 2016, Eqs. 1–8.

**In-plane closed form.** In a plane containing the symmetry axis, take $\hat{\mathbf n} = (\sin\psi, 0, \cos\psi)$, where $\psi$ is the angle between
the wave normal and the axis. Then the SH wave decouples, and the quasi-longitudinal (qP) and quasi-shear (qSV) waves satisfy a 2 × 2 problem.
Its eigenvalues are

$$
\rho v^2_{\pm} = \tfrac12\Big[(c_{11} + c_{44})s^2 + (c_{33} + c_{44})c^2 \pm \sqrt{\big((c_{11} - c_{44})s^2 - (c_{33} - c_{44})c^2\big)^2 + 4(c_{13} + c_{44})^2 s^2 c^2}\Big],
$$

with $s = \sin\psi$, $c = \cos\psi$; $+$ gives qP and $-$ gives qSV. Only $c_{11}, c_{13}, c_{33}, c_{44}$ and $\rho$ enter.

**Rotation in the plane.** A grain at angle $\phi$ (the symmetry axis measured from $+x$ towards $+z$) and a direction $\theta$ (same reference)
give $\psi = \theta - \phi$. No tensor rotation is needed for in-plane propagation.

For 308 with $\rho$ = 8000 kg/m³ (assumed: Nowers gives no density), the qP phase velocity is:

| $\psi$ | 0° (along the grain) | 30° | 45° | 60° | 90° |
|---|---|---|---|---|---|
| $v_\text{phase}$ (m/s) | 5196 | 6104 | 6342 | 6276 | 5734 |
| $\lvert v_g\rvert$ (m/s), group angle | 5196, 0° | 6278, 43.5° | 6350, 47.9° | 6326, 52.8° | 5734, 90° |

**Group (energy) velocity.** With $v(\psi)$ the phase velocity, the energy direction deviates from the wave normal by
$\Delta = \arctan(v'/v)$ (beam skew; up to about 14° here), and

$$
|\mathbf v_g| = \sqrt{v^2 + v'^2},\qquad \psi_g = \psi + \arctan\frac{v'}{v},\qquad \mathbf v_g\cdot\hat{\mathbf n} = v .
$$

`group_velocity` takes $v'$ by central differences. `RayVelocity(kind="group")` inverts $\psi \mapsto \psi_g$ on a 7201-point table
(periodic linear interpolation), returning the group speed whose **energy direction** is $\theta$. The inversion is unique when
$\psi_g$ is monotonic in $\psi$, i.e. the qP slowness curve is convex with no cusps. This is checked when the table is built.

**Phase speed ≥ ray speed in the same direction.** The wavefront after unit time is the envelope of the planes $\hat{\mathbf n}\cdot\mathbf x = v(\hat{\mathbf n})$.
So $v(\hat{\mathbf n})$ is the **support function** $h(\hat{\mathbf n}) = \max_{\mathbf p \in W}\mathbf p\cdot\hat{\mathbf n}$ of the (convex) wavefront $W$. The ray speed in direction
$\hat{\mathbf n}$ is the radius $R(\hat{\mathbf n})$, with the point $R\hat{\mathbf n} \in W$. Hence

$$
v_\text{phase}(\hat{\mathbf n}) = h(\hat{\mathbf n}) \ \ge\ R(\hat{\mathbf n})\,\hat{\mathbf n}\cdot\hat{\mathbf n} = v_\text{ray}(\hat{\mathbf n}),
$$

with equality only along the symmetry directions. Travel times computed with phase speeds along straight segments (Nowers'
Eq. 9) are therefore systematically **early**.

## 2. Grain map (`weld_map`)

The weld is divided into square sub-regions (Nowers: 1 mm × 1 mm), each with a constant grain angle. `CellMap` stores the angle at the cell
centres, with NaN for the isotropic parent. `lookup` returns the angle of the cell containing a point.

**Ogilvy map** (Nowers 2014, Eq. 11), used as a stand-in until the MINA pass sequence is available:

$$
\phi(x, z) = \operatorname{atan2}\!\big(w(z),\ x\big),\qquad w(z) = \tfrac{W_1}{2} + (Z - z)\tan\alpha ,
$$

where $w$ is the local weld half-width, $W_1$ the root gap, $\alpha$ the fusion-face angle, $Z$ the thickness, and $z$ the depth below the cap
centre. This gives 90° (vertical grains) on the centreline, 45° at the right-hand fusion face and 135° at the left-hand one.

**Interpretation.** The paper prints the numerator as $W_1/2 + (z - Z)\tan\alpha$. With $z$ measured down from the cap, that is negative
everywhere above the root. The half-width reading reproduces the paper's stated range of 45 to 135°.

## 3. Graph ray tracing (`raytrace`)

**Network.** Random nodes, uniform at density $\varrho$ (Nowers 2014: 4 per mm²), plus fixed nodes (array elements, defect centres).
Random rather than regular placement avoids preferred directions (Nowers 2016). A directed edge joins every pair closer than the jump
radius $r_J$ (Nowers 2014: $r_J = Q\sqrt2\,a \approx$ 2.8 mm).

**Edge cost** (Nowers 2016, Eq. 9):

$$
t_{12} = \frac{d_{12}}{c\big(\phi_1, \theta_{12}\big)},
$$

the speed of the **start** node's cell along the edge direction $\theta_{12}$; $c_{\text{parent}}$ applies outside the weld. The two options are:
- `RayVelocity("phase")`: Nowers' choice, used to reproduce them;
- `RayVelocity("group")`: Fermat-consistent, because along a straight segment energy travels at the group speed of that direction.

**Shortest times.** Dijkstra from each source to every node (`scipy.sparse.csgraph.dijkstra`). A* with an admissible heuristic,
$h = \eta\,\lVert\mathbf x - \mathbf x_g\rVert / c_\text{ref}$ with $\eta = 0.8$ and $c_\text{ref}$ = the parent speed (Nowers), returns the same optimum for one target. Dijkstra
returns every target and pixel at once, which an array needs: Nowers 2014 recommends Dijkstra when many targets are needed.

**Ray angles** (Nowers 2016, Eq. 13). The propagation direction arriving at a node is the mean of the unit vectors from each of the $J$
preceding path nodes to it ($J$ = 4, about the last 5 mm). The departure direction from a source uses the next $J$ nodes.
`polar_to_ray_angle` converts a direction angle (from $+x$ towards $+z$) to the element-ray convention (from $+z$ towards $+x$).

**Time maps.** The node times from each element are interpolated linearly (Delaunay, `LinearNDInterpolator`) onto image pixels. They give
the delay tables for ray-traced TFM (`tfm_image_delays`: pair delay $\tau_i(\mathbf p) + \tau_j(\mathbf p)$, otherwise identical to `tfm_image`).

## 4. FMC through the weld (`synthesize_ray_fmc`)

Nowers 2016, Eq. 15, written in the absolute-amplitude form of `synthesize_contact_fmc` (`docs/model_b_smatrix_fmc.md`):

$$
F_{ij}(\omega) = P(\omega)\,K_0\,\frac{\lambda}{\sqrt{L_i L_j}}\, D(\vartheta_i)\, s(\vartheta_i)\, D(\vartheta_j)\, s(\vartheta_j)\,
e^{i\omega(t_i + t_j)}\, S(\alpha_i, \alpha_j, \omega),
$$

where:
- $t$ = ray travel time; $L$ = ray path length;
- $\vartheta$ = departure angle at the element (parent Miller–Pursey directivity $D$, strip factor $s$);
- $\alpha$ = arrival angle at the defect;
- $S$ = the **isotropic** library S-matrix (`PlacedSMatrix`), looked up at the arrival angles.

As in Nowers, there is no ray-tube (anisotropic) spreading, no transmission loss at grain boundaries, no attenuation and no grain scattering.
In an isotropic medium with straight-ray inputs it equals `synthesize_contact_fmc` to $10^{-10}$ (test).

## 5. Verification

**Unit tests** (`tests/test_anisotropy_christoffel.py`, `tests/test_anisotropy_raytrace.py`):

| Test | Result |
|---|---|
| closed form vs full 3 × 3 Christoffel eigenvalues, 9 angles | equal to $10^{-12}$ (qP and qSV) |
| isotropic limit | $v_P$, $v_S$ constant; group = phase |
| group velocity | $\lvert v_g\rvert \ge v$; $\mathbf v_g\cdot\hat{\mathbf n} = v$; no skew along the symmetry directions; table inversion exact |
| isotropic block, 4 / mm² | graph times ≥ straight times and < +50 ns; arrival angles within 6° |
| homogeneous TI (grain 60°), group edges | times equal $d/v_\text{ray}$ to ± 50 ns |
| homogeneous TI, phase edges | earlier than group edges by > 50 ns (§1) |
| two layers (isotropic over TI 45°), group edges | equals the brute-force Fermat minimum over the interface point to ± 50 ns |
| Ogilvy map | 90° / 45° / 135° at centreline / right / left face; parent cells NaN |
| delay-table TFM | equals `tfm_image` for straight-ray delays to $10^{-12}$ |
| ray synthesis | equals `synthesize_contact_fmc` for straight rays to $10^{-10}$ |

**Network numerics** (weld-experiment validation 09). Source at the surface, 21 targets 15–55 mm deep, 5 seeds:

| Density (nodes / mm²) | 2 | 4 (Nowers) | 8 |
|---|---|---|---|
| isotropic time error, mean / p95 / max (ns) | 19.9 / 40.1 / 59.5 | **5.2 / 8.9 / 14.2** | 1.2 / 2.1 / 2.9 |

The error falls about 4× per doubling of the density. At Nowers' density it is well inside their ±50 ns target.

**Phase vs group** in a homogeneous TI block (grain 60°), same targets:
- group edges: +4 ns mean, i.e. network noise;
- phase edges: **−220 ns** mean.

Over these 15–55 mm paths Nowers' phase-velocity edges are early by about 0.2 µs, close to half a period at 2 MHz, one way.
Reproducing Nowers uses phase edges. Physically consistent travel times need group edges.

## 6. Limitations

- **Weld map.** Ogilvy stand-in (no pass structure), until MINA's pass sequence is available.
- **Density.** 308 density is assumed.
- **Mode.** qP only. No mode conversion at grain boundaries.
- **Amplitudes.** As Nowers (§4): times and angles only change; beam focusing and defocusing in the weld are not modelled.
- **Isotropic S-matrix** for a defect inside anisotropic metal (Nowers).
- **Time maps** are interpolated from the random network, so near-surface pixels outside the node hull get no delay.
