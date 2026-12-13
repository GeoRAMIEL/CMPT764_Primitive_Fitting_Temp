# Handoff: Segment → per-part Spherical Harmonic (SH) primitive fitting

**Project:** course project on fitting parametric primitives to 3D shapes.
**Goal of this branch:** add a new primitive type, a *low-degree SH star-domain primitive*, and fit one per segmented part using ResFit-style gradient optimization on an occupancy field. Compare against the existing SuperFrusta/ResFit baseline.

---

## 1. Context the CLI session needs

- **Inputs from the instructor** (also the format of the unseen test shapes, which are released the day before the presentation): mesh `.obj`, voxel/SDF `.npz`, surface points `.ply`. Inspect the `.npz` keys before writing loaders; don't assume names.
- **Existing components to reuse:**
  - **PartField:** segmentation. The planned pipeline takes a mesh (optionally an SDF) and outputs per-part SDFs organized in PartField's hierarchical part tree. Segmentation experiments are already running in this repo.
  - **ResFit:** gradient-based primitive fitting (SuperFrusta). **Its reconstruction loss is on an occupancy field.** Reuse its point sampling, occupancy loss, optimizer setup and any union operator it has. **Leave out its parsimony component** (the SDF-related part) for now.
- **Things to reuse from ResFit (look these up in its code; don't assume):**
  1. how query points are sampled (uniform in bbox vs. near-surface, ratios),
  2. the exact occupancy loss (BCE? weighted?) and the occupancy sharpness/temperature,
  3. how primitives are combined (max / smooth-max / sum-then-sigmoid),
  4. the optimizer, learning rates and schedule,
  5. the evaluation metrics and the shape normalization convention.
  The SH primitive should plug in as **another primitive class that returns per-point occupancy**, so the rest of ResFit's loop works unchanged.

---

## 2. The SH primitive

A star-shaped solid around a center: every ray from the center leaves the surface exactly once. The surface is described by a radius function on the unit sphere, written as a short SH series, inside a local affine frame.

### Parameters (per primitive)

| Name | Shape | Notes |
|---|---|---|
| `t` | 3 | center (translation) |
| `rot` | 3 (axis-angle) or 6 (6D rotation) | orientation |
| `log_s` | 3 | log of per-axis scale; `s = exp(log_s)` |
| `c` | `(L+1)² − 4` | SH coefficients for degrees **2..L only** |

Total for L=3: 3 + 3 + 3 + 12 = **21 params** (superquadric ≈ 11, so this is comparable).

**Why degrees 0 and 1 are dropped:** the affine frame already covers them. Degree 0 (overall size) duplicates isotropic scale, and degree 1 is approximately a translation. Dropping them removes redundant parameters. Degree 0 + anisotropic scale = exact ellipsoid, and degrees 2..L add the shape detail on top of that.

### Evaluation (occupancy of query points `x`, shape `[N,3]`)

```
x_loc = R(rot)^T (x − t) / s           # into the local, unit-ish frame
rho   = ||x_loc||                       # clamp: rho = sqrt(||x_loc||² + 1e-12)
d     = x_loc / rho                     # unit direction
r     = exp( clamp( Σ_{l=2..L} Σ_m c_lm · Y_lm(d), -3, 3 ) )   # radius, always > 0; r = 1 when c = 0
occ   = sigmoid( alpha · (1 − rho / r) )
```

- `r = exp(...)` means **any coefficients give a valid, non-self-intersecting shape.**
- `occ` takes the same form as NSD's primitive occupancy (they use alpha = 100). Anneal alpha (e.g. 10 → 100) if early gradients vanish.
- `rho − r` has the right **sign** and **zero surface**, but it is NOT a Euclidean SDF: it measures distance along the ray from the center. That's fine for the occupancy loss. If an SDF is ever needed (e.g. if parsimony is brought back), use `(rho − r) / ||∇_x(rho − r)||` via autograd as a first-order distance estimate.

### Real SH basis

Evaluate the basis **directly from the unit vector `(x,y,z)`**, never via θ/φ with atan2, which breaks at the poles and where the angle wraps around. Constants for l ≤ 3 (the same as 3D Gaussian Splatting's `eval_sh`). **They were checked to be orthonormal numerically: max |Gram − I| ≈ 1.4e-7 with 200k Fibonacci points.** Signs are irrelevant for fitting.

```python
C0 = 0.28209479177387814
C1 = 0.4886025119029199
C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005,
      -1.0925484305920792, 0.5462742152960396]
C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658,
      0.3731763325901154, -0.4570457994644658, 1.445305721320277,
      -0.5900435899266435]

def sh_basis(d):  # d: [N,3] unit vectors -> [N,16]
    x, y, z = d.unbind(-1); xx, yy, zz = x*x, y*y, z*z
    return torch.stack([
        C0*torch.ones_like(x),                       # l=0
        -C1*y, C1*z, -C1*x,                          # l=1
        C2[0]*x*y, C2[1]*y*z, C2[2]*(2*zz-xx-yy),    # l=2
        C2[3]*x*z, C2[4]*(xx-yy),
        C3[0]*y*(3*xx-yy), C3[1]*x*y*z,              # l=3
        C3[2]*y*(4*zz-xx-yy), C3[3]*z*(2*zz-3*xx-3*yy),
        C3[4]*x*(4*zz-xx-yy), C3[5]*z*(xx-yy), C3[6]*x*(xx-3*yy),
    ], -1)
```

For L ≥ 4 use `e3nn.o3.spherical_harmonics(range(L+1), d, normalize=True, normalization='integral')`, or extend the table. Add a unit test that re-runs the orthonormality check: Fibonacci points with equal weights 4π/N, |Gram − I| < 1e-5.

### Explicit mesh (for visualization and Chamfer)

Because each primitive is star-shaped, a mesh comes for free. Take N Fibonacci directions on the unit sphere, triangulate them once (the convex hull of the unit points gives a sphere triangulation), then map each vertex `d → t + R · (s ⊙ (r(d) · d))`. Same connectivity for every primitive.

---

## 3. Pipeline: Segment → fit SH per part → (optional) joint refine

### Step A: Segmentation
- Run PartField on the input. Use the per-part SDFs if the pipeline produces them.
- If only face/point labels are available: build per-part interior labels by taking interior grid points (from the instructor's SDF, sdf < 0) and assigning each one the label of its nearest labeled surface point.
- Keep the **hierarchical tree**: Step D uses it to split parts adaptively.
- Keep the segmenter behind a small interface (`segment(shape) -> list[PartTarget]`) so other segmenters can be swapped in.

### Step B: Initialize each part's primitive
- **Center `t`:** the interior point of the part farthest from the part surface (max −SDF), i.e. a medial-axis-like point. Avoid the plain centroid, which can lie outside curved parts (rays from an outside center can cross the surface twice). Fall back to the centroid if it's inside.
- **Rotation and scale:** PCA of the part's interior points. For a solid ellipsoid, variance along an axis = a²/5, so set `s_k = sqrt(5 · λ_k)` and `R` = eigenvectors (fix the determinant to +1).
- **SH coefficients:** `c = 0`, which starts the primitive as exactly the PCA ellipsoid.

### Step C: Fit each part independently
- **Query points:** follow ResFit's sampling. Include near-surface samples of the part.
- **Masked occupancy loss per part k:**
  - positives: points inside part k → target 1
  - negatives: points outside the **whole shape** → target 0
  - points inside **other** parts → **ignored** (or very low weight)
  This lets primitives overlap a bit at joints, which avoids gaps at the seams; the union is judged against the full shape later.
- **Regularizers:**
  - smoothness: `λ_smooth · Σ_lm [l(l+1)]^p · c_lm²` (try p = 1 or 2)
  - center inside the part: penalize `relu(sdf_part(t))`, with the SDF sampled trilinearly from the grid. The center must stay inside the part for the star-shape assumption to hold.
- **Unlock degrees gradually:** first optimize `t, rot, log_s` only (the ellipsoid), then unlock l=2, then l=3 (and l=4 if needed). Zero-init the newly unlocked coefficients.
- Parts are independent, so batch them (vectorize over K primitives) rather than looping.

### Step D: Adaptive split (simple parsimony, no SDF needed)
- After fitting, compute per-part IoU of primitive vs. part occupancy.
- If IoU < threshold (start with ~0.8; tune), replace the part with its **children in the PartField tree** and fit those. Recurse up to a max depth or primitive budget.
- This targets non-star-shaped parts (e.g. a whole chair frame) and keeps the primitive count low where one primitive is enough.

### Step E (optional): Joint refinement
- Initialize from the per-part fits and optimize all primitives together against the **global** occupancy, using ResFit's union operator.
- NSD's composite is `sigmoid(Σ_i occ_i)` (summing so every primitive gets gradients). Hard max can starve primitives; compare against ResFit's choice.
- Use a small learning rate and few steps; the goal is closing seams, not re-deciding the decomposition.

---

## 4. Evaluation and baseline comparison

- Metrics: reuse ResFit's. At minimum: volumetric IoU, Chamfer distance (from the explicit meshes or marching cubes on the union), **number of primitives**, **total parameter count**, and runtime per shape.
- Compare against: (1) the ResFit/SuperFrusta baseline, (2) SH primitives at L = 2, 3, 4, (3) with/without adaptive split, (4) with/without joint refinement.
- Expected story (state it honestly in the presentation): SH primitives should win on organic, rounded parts (animals, figurines, heads) and lose on CAD-like parts with flat faces and sharp edges. Flat faces and sharp edges need many SH degrees, so at low degree boxes come out pillow-shaped. Pick test shapes that show both cases.
- Because the unseen shapes arrive the day before the presentation: **the whole pipeline must run end-to-end from `.obj` / `.npz` / `.ply` with one command** and default hyperparameters. Prioritize robustness over tuning.

---

## 5. Suggested code layout

```
sh_prim/
  sh_basis.py        # real SH (l<=3 table above; e3nn fallback for higher L) + orthonormality test
  sh_primitive.py    # nn.Module: params, occupancy(x), radius(d), explicit_mesh()
  init.py            # medial-ish center, PCA frame
  fit_part.py        # masked occupancy loss, regularizers, degree schedule
  split.py           # IoU check + PartField-tree refinement
  refine.py          # joint optimization with union operator (reuse ResFit's)
  segment_adapter.py # PartField -> list[PartTarget]; swappable
  eval.py            # IoU, Chamfer, counts; same as ResFit's metrics
  run.py             # one-command end-to-end
tests/
  test_basis.py      # orthonormality
  test_primitive.py  # see below
```

### Sanity tests (do these before real shapes)
1. Sphere target → c stays ≈ 0, `s` isotropic, IoU ≈ 1.
2. Rotated, anisotropic ellipsoid → recovered by the affine frame alone (stage 1).
3. Peanut / dumbbell-ish star-shaped blob → needs l=2..3; IoU should jump when l=2 is unlocked.
4. Cube → expect a rounded fit; record IoU vs. L as a known limitation.
5. Gradients stay finite for query points at/near the center (the eps clamp on `rho`).
6. A non-star target (e.g. a U shape) → low IoU, and the split step should trigger.

---

## 6. Milestones (in order)

1. `sh_basis.py` + tests 1–2, 5.
2. `SHPrimitive` plugged into ResFit's loop as a new primitive class, fitting a **single whole shape** (no segmentation) to validate loss/sampling.
3. PartField adapter + per-part masked fitting (Steps A–C) on a few training shapes.
4. Adaptive split (Step D).
5. Joint refinement (Step E), only if seams are visibly bad.
6. Evaluation sweep vs. baseline; one-command `run.py` tested on the instructor's file formats.

## 7. Open decisions (flag, don't silently pick)
- Max degree L (default 3; try 4).
- Union operator for refinement: whatever ResFit uses vs. NSD-style sum.
- Split threshold and max tree depth / primitive budget.
- Whether to bring back ResFit's SDF-based parsimony later. That would need the gradient-normalized pseudo-SDF from §2.
- Alternative segmenters to try behind `segment_adapter.py`.

---

## 8. References
- **NSD:** Kawana et al., *Neural Star Domain as Primitive Representation*, NeurIPS 2020 (arXiv 2010.11248). The closest precedent: multiple star-domain primitives, but each radius is an MLP; SH appears only in their theory. The occupancy formula above follows their Eq. 6.
- **MASH:** Li et al., *Masked Anchored SpHerical Distances*, SIGGRAPH 2025 (arXiv 2504.09149). Anchored SH distance patches fit by differentiable optimization; useful for optimization tricks.
- **FSH3D:** Li et al., arXiv 2406.08308. One SH per shape, Fibonacci sampling grid + analytic weights. Only the Fibonacci direction sampling is borrowed here (meshing, uniform directions).
- **SHARC** (arXiv 2604.01894) and **SADH** (arXiv 2606.07337): many anchored SH functions merged by Poisson; dense representations, not primitives.
- **Eschweiler et al.**, *Spherical Harmonics for Shape-Constrained 3D Cell Segmentation* (arXiv 2010.12369): one low-degree SH per instance.
- SH code: 3D Gaussian Splatting `utils/sh_utils.py` (`eval_sh`), `e3nn.o3.spherical_harmonics`.