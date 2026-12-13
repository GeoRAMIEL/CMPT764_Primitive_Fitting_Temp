# sh_fitting — segment → per-part spherical-harmonic (SH) star-domain primitives

New primitive type for the CMPT464 project: a **low-degree SH star-domain primitive**, fitted one
per part of PartField's part tree, with ResFit's occupancy loss and an adaptive, fitting-aware
tree cut. Implements `../docs/sh_primitive_idea_handoff.md`. All code here is ours. SuperFit is
**imported, never edited or copied**: point sampling + curvature weights, target meshing, the
evaluation helpers. The ResFit loss is re-implemented (it needs our primitive), with the source
lines cited in docstrings. `superfit/` is untouched.

```
source ../.venv/bin/activate                      # SuperFit venv (torch 2.9.1+cu130)
python run.py --shape dog                         # reference shape, defaults
python run.py --obj new/new.obj [--npz new/voxel_and_sdf.npz] --tag default   # unseen shape, one command
./run_sweep.sh                                    # all ablations x 5 shapes
python summarize.py                               # table vs ResFit -> ../outputs/sh_fitting/summary.txt
python tests/test_basis.py; python tests/test_primitive.py; python tests/test_split.py
python tests/sanity_fits.py [--L 4]               # handoff sanity shapes 1-4, 6
python ../tools/render_compare.py ../reference_models_processed/dog/dog.obj ../outputs/sh_fitting/dog_default out.png
```
For an unseen shape `run.py` runs our PartField pipeline first if `outputs/partfield_sdf/<name>/` is missing
(about 35 s), then fits with default hyperparameters.

## Layout
| file | what |
|---|---|
| `sh_prim/sh_basis.py` | real SH of any degree from unit vectors (Cartesian Legendre recurrence, no θ/φ); 3DGS table for tests; Fibonacci sphere |
| `sh_prim/sh_primitive.py` | `SHPrimitives`: K batched primitives (t, 6D rotation, log s, SH coeffs l=2..L), ray SDF, ResFit soft occupancy, explicit meshes |
| `sh_prim/targets.py` | `ShapeTarget` (ResFit point sets in SuperFit's frame), `PartSet`/`GridParts` (masked per-part labels) |
| `sh_prim/segment_adapter.py` | `load_shape` (SuperFit's target), `PartFieldTree` (+ geometric 2-means splits), `GeometricTree` (no segmenter) |
| `sh_prim/init.py` | centroid/medial center + PCA ellipsoid init; random init (ablation) |
| `sh_prim/fit.py` | batched masked per-part fit with degree schedule (Step C); joint refinement of the union (Step E) |
| `sh_prim/split.py` | adaptive split down the tree by part IoU + surface coverage, with bottom-up collapse (Step D) |
| `sh_prim/eval.py` | SuperFit `eval_shape` metrics for our union; part IoU; part coverage |
| `run.py`, `run_sweep.sh`, `summarize.py` | pipeline, sweep, results table |

## Method

**Primitive.** In a local frame `x_loc = Rᵀ(x − t)/s`, the surface is `ρ = r(d)` with
`r(d) = exp(clamp(Σ_{l=2..L} Σ_m c_lm Y_lm(d), ±3))`, `ρ = ‖x_loc‖`, `d = x_loc/ρ`. Any coefficients give a
valid star-shaped solid, and `c = 0` is the ellipsoid with semi-axes `s`. Degrees 0 and 1 are left out
because the affine frame covers them. Parameters per primitive: 9 + (L+1)² − 4 = **21 (L=3)**, 30 (L=4).

**Implicit function (deviation from the handoff).** The handoff's `sigmoid(α(1 − ρ/r))` is unitless.
To reuse ResFit's loss unchanged, we use the *distance along the ray from the center*, in world units:
`f(x) = ‖x − t‖·(1 − r/ρ) = ‖s⊙d‖·(ρ − r)`. The sign and zero set are exact, `|f| ≥` Euclidean distance,
and it is smooth except at the center itself (eps-clamped `ρ`; `f = 0` exactly at `t`, gradients finite,
tested). Occupancy is ResFit's `sigmoid(−tanh(k f)·k)`, k log-annealed 10 → 15. `pseudo_sdf()` gives
the gradient-normalized `f/‖∇f‖` if a real SDF is ever needed (e.g. to bring back parsimony).

**Loss (ResFit, `superfit/optim/fast_opt.py`, `optim/losses.py`).** Facts taken from its code:
- query points: 64³ grid nodes in the dilated target (sdf ≤ 0.15); 100k area-uniform surface samples with
  curvature weights; surface-adjacent points = those samples + uniform jitter ±0.025, renewed every 100
  iterations, 25% of them drawn on the predicted surface (BIDIR);
- loss: `2·occMSE(grid) + 2·occMSE(surface-adjacent) + 1·f(surface)²`, each weighted by (1 + curvature)
  and averaged over points with predicted sdf ≤ 0.05 (LOSS_BAND);
- Adam, lr 0.01; best iterate kept;
- union in evaluation: hard min (SmoothUnion with k=0); evaluation = `eval_shape` in SuperFit's frame.

Left out: the parsimony terms (existence logits, primitive count, overlap/un-overlap), the
surface-adjacent SDF term (our `f` is not Euclidean off the surface), stochastic preconditioning.
One change: positives are always inside the loss mask (`band_keep_positive`). ResFit can skip points
the prediction doesn't reach because MSD seeds primitives everywhere; a single PCA ellipsoid per part
has to grow into them. Turn it off with `--no_band_keep_positive`.

**Per-part fit (Step C).** Labels per part k: 1 = inside the shape and in part k, 0 = outside the shape,
ignored = inside another part (the same rule as `tools/partwise_resfit.py`'s don't-care mode), so primitives
can overlap at joints without leaving gaps. All K primitives are fitted in one batch. Regularizers:
`1e-4·Σ[l(l+1)]·c²` and `10·relu(sdf_part(t))` (center stays in its part). Degree schedule: affine only,
then l ≤ 2, then l ≤ 3 (l ≤ 4), 250 iterations each; newly unlocked coefficients start at 0 (they are
masked before that, so Adam never moves them).

**Init (Step B).** PCA of the part's interior voxels (`s = √(5λ)`, det R = +1), centered at the centroid
if it is deep inside the part (part SDF ≤ ½ of the deepest), otherwise at the deepest interior point.

**Adaptive split (Step D).** Start from the tree's root (one primitive). Split a part if
**part IoU < 0.8** or **surface coverage < 0.95** (the fraction of the part's outer-surface samples within
0.05 of its primitive's explicit surface). Coverage was added because thin protrusions (dog tail and snout)
barely move IoU but dominated Chamfer (dog CD 1.69 → 0.087). A part is replaced by its PartField children.
Below the tree's leaves (K_max = 20), or when PartField's children are empty, it is split **geometrically by
2-means**. The 2-means partition is the half-space cut by the centroids' bisector plane, so a child's
part SDF is `max(parent, ±plane)`: exact and cheap. Nodes with < 0.2% of the shape's volume are
dropped (some sofa leaves are surface-only, with no interior). Bottom-up collapse: a split is undone if the
children's union does not beat the parent primitive's IoU on the parent's region by 0.02.
Budget: 24 primitives.

**Joint refinement (Step E, `--refine`).** All primitives are fitted to the whole shape through the
hard-min union (ResFit's evaluation union), lr 0.002, 200 iterations, k = 15, center regularizer kept.

## Sanity tests (`tests/`, handoff §5)
`test_basis`: orthonormality on 200k Fibonacci points, max|Gram − I| = 1.4e-7 (L=3), 4.8e-7 (L=6);
equals the 3DGS table up to sign; finite at the poles. `test_primitive`: c = 0 ⇒ ellipsoid; the explicit mesh
lies on f = 0 (|f| < 1e-4) and is watertight; gradients are finite at and near the center; sign(f) ⇔ ρ < r.
`sanity_fits.py` (L=4, 100 iterations per stage):

| shape | train IoU l≤1 / 2 / 3 / 4 | eval IoU@128 | note |
|---|---|---|---|
| sphere | 1.000 / 1.000 / 1.000 / 1.000 | .998 | c stays 0, s = (.600,.600,.599) |
| rotated ellipsoid | .999 / .999 / .999 / .999 | .999 | s = (.251,.399,.748) vs (.25,.40,.75) |
| peanut | .701 / .830 / .977 / .978 | .977 | jumps once l = 2 and 3 are unlocked |
| cube | .727 / .770 / .771 / .899 | .892 | needs l = 4 (cubic symmetry); pillow shape |
| U (non-star) | .437 / .426 / .476 / .481 | .386 | `test_split`: 2-means splits → 8 prims, .862 |

## Results
See `RESULTS.md`. Short version: L4 + refine beats whole-shape ResFit on the dog, ties on the pot, trails on hand/sofa/rod (flat faces); runtime 1.4–3.8× lower than ResFit except on the sofa (151 s vs 94 s).

## Open decisions (handoff §7)
- max degree L: default 3; L = 4 in the sweep.
- union for refinement: hard min (ResFit's evaluation union); NSD-style sum not tried.
- split thresholds (IoU 0.8, coverage 0.95 @ 0.05, collapse gain 0.02) and budget 24: hand-set on the
  5 training shapes, not tuned per shape.
- ResFit's SDF-based parsimony: not brought back.
- other segmenters: `GeometricTree` (no segmenter, 2-means only) is the one alternative, run as an ablation.
