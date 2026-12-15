# CMPT 464/764 Final Presentation — Slide Draft

**Title:** Segmentation-Guided Spherical-Harmonic Primitives for 3D Shape Abstraction  
**Total Duration:** `10:00` (14 content slides + 3 section index reminders of `0:05` each) + 2 Q&A backup slides (excluded from main clock)  
**Team Format:** 4 speakers (`Speaker 1` – `Speaker 4`), 2:15–2:45 each  
**Grounding:** Every method detail, file path, and metric comes directly from `part_sdf/`, `sh_fitting/`, `tools/PARTWISE_RESFIT.md`, `sh_fitting/RESULTS.md`, and `superfit` (`feat/part_wise`, commit `0e58a63`). Unrendered figures and pending runs are marked `[TODO]`; ready figures are in `./assets/`.

---

## Speaker & Timing Overview

| Speaker | Slides | Slide Count | Duration | Section Focus |
|---|---|---|---|---|
| **Speaker 1** | Slides 1–4 | 4 | `2:15` | Problem, Failure of Global & Fixed-Partition Fitting, Our SH Primitive |
| **Speaker 2** | Index 1 → 2, Slides 5–7 | 3 | `2:30` | System Overview, PartField Volumetric Part SDFs & Cut-Face Don't-Care Masks |
| **Speaker 3** | Index 2 → 3, Slides 8–10 | 3 | `2:30` | Part-Wise ResFit Lesson, Masked SH Fitting, Adaptive Split & Joint Refinement |
| **Speaker 4** | Index 3 → 4, Slides 11–14 | 4 | `2:45` | Main Benchmark (Baseline & SOTA), Live 5-Shape Visual Comparison, Ablations, Honest Limitations & Unseen-Model Readiness |
| **Total (Main Talk)** | **Slides 1–14 + 3 index reminders** | **14** | **`10:00`** | **Exact 10-minute main clock** |
| **Backup Q&A** | Slides B1–B2 | 2 | *(Q&A)* | Attribution Matrix, Unseen-Shape Path, Sanity Tests & Seed/Failure Deep-Dive |

*Time verification:* `0:45 + 0:25 + 0:20 + 0:45` (`2:15` = 135 s) + `0:05 + 0:45 + 0:50 + 0:50` (`2:30` = 150 s) + `0:05 + 0:45 + 0:50 + 0:50` (`2:30` = 150 s) + `0:05 + 0:45 + 0:40 + 0:35 + 0:40` (`2:45` = 165 s) = **`10:00`** (600 s). Each `0:05` is a section index reminder; the incoming speaker owns it. Slide 13 has `0:35`, so that Slide 11 (two table views) has `0:45` inside Speaker 4's `2:45`.

### Section Progress Index

The talk has 4 numbered parts. The audience must always see which part is active.

| Part | Title | Speaker | Slides |
|---|---|---|---|
| **Part 1** | Problem & Our Primitive | Speaker 1 | 1–4 |
| **Part 2** | Pipeline, Part SDFs & Cut-Face Masks | Speaker 2 | 5–7 |
| **Part 3** | Fixed-Cut Lesson, Optimization & Adaptive Split | Speaker 3 | 8–10 |
| **Part 4** | Benchmarks, 5-Shape Visuals, Ablations & Limitations | Speaker 4 | 11–14 |

- **Section Index Reminder slide:** each time a part completes, show one transition slide for `0:05` at the speaker handoff. It marks completed parts with `✓`, the next part with `▶` in bold, and later parts in grey.
- **Persistent progress strip:** every content slide carries a subtle footer (or header) strip `1 Problem · 2 Part SDFs · 3 Fitting · 4 Results`, with the active part highlighted and the other parts dimmed.
- **Closing index:** the last beat of Slide 14 shows all 4 parts marked `✓` before Q&A (no extra time).

---

## Page-by-Page Slide Outline

### Speaker 1 — Problem & Our Primitive (`2:15`)

#### Slide 1: Problem — Mesh Input and Primitive Output | Speaker 1 | `0:45`
- **Purpose:** Introduce 3D primitive fitting by showing what goes in, what comes out and why compact parts help with editing.
- **Key points:**
  - **Why it matters:** dense triangle soups (e.g., `sofa` has 267k faces) are heavy and unstructured; compact parametric primitives give interpretable parts and lightweight geometry for editing, CAD reverse-engineering, collision proxies, and analysis.
  - **Input:** an arbitrary 3D mesh (`.obj`, optionally with `voxel_and_sdf.npz`), including messy non-watertight triangle soups (`sofa`) or unseen test meshes, with zero category-specific training.
  - **Output:** a small, interpretable set of parametric primitives whose union reconstructs the 3D shape, evaluated on volumetric IoU@128, bidirectional surface IoU (BiSurfIoU), Chamfer distance (CD@2048), primitive/float count, and overlap.
- **Visual / On-screen layout:**
  - Live 3D: **Input → Output**, the `dog` mesh beside its 17 fitted SH primitives (`assets/meshes/dog_sh_prims.json`, IoU@128 0.9701); one shared camera. `(click)` the primitives move apart. `(click)` they reassemble into the dog.

#### Slide 2: Why Global & Fixed-Partition Fitting Fails | Speaker 1 | `0:25`
- **Purpose:** Show the concrete failure modes of global ResFit without semantics and of naive fixed-partition fitting, on a shape our method is good at (`dog`).
- **Key points:**
  - **Cut-face seam artifact:** fitting parts independently without masking internal cuts forces primitives to stop at artificial boundaries, leaving interior gaps on 3–15% of the fitted surface (`plain` part-wise ResFit). With the cut faces as don't-care, the parts overhang across the cut and the gap drops to ≤ 1.6%.
  - **Global ResFit baseline (SuperFit, CVPR 2026 Oral):** iteratively fits SuperFrusta via geometric decomposition (MSD) without semantics; takes 265–332 s on organic shapes (`dog`, `hand`, `pot`).
  - **Why "segment first" fails (SuperFit's critique):** a fixed partition makes every part pay for at least one primitive. A fixed `K = 8` cut grows the count from 16 to 49 on `dog` and from 12 to 46 on `hand` (`tools/PARTWISE_RESFIT.md`, K8 don't-care against whole-shape ResFit).
  - **Design requirement:** use segmentation as a *hierarchical proposal*, mask internal cut faces as don't-care, and let fitting error decide where to cut the tree.
  - **No `rod` on this slide:** the `rod` is a shape our method is weak on, so it is not used as a rationale. It appears as a limitation on Slide 14.
- **Visual / On-screen layout (done, live 3D with WebGL2 fallback):**
  - Left: the `dog` as its 17 fitted SH parts (`data-vp="failDog"`), with the legend `exterior` (blue) / `internal cut face` (crimson). A crimson area is the part of a primitive's surface that lies inside another primitive, i.e. the face at an internal cut.
  - Right: animated cross-section SVG, `plain` (`3–15%` seam gap) above `don't-care` (`≤1.6%` overhang).
  - Click steps (2 beats):
    - Beat 0: the parts are apart and the crimson cut faces are in view; the SVG shows the gap (plain) and the overhang (don't-care).
    - `(click)` Beat 1: the parts snap together and the union hides every cut face; the don't-care seam of the SVG closes and stays closed; two numbers appear (`265–332 s` global ResFit on `dog`, `hand`, `pot`; `16→49`, `12→46` prims at fixed `K = 8` on `dog`, `hand`) with the need line (`tree proposal`, `masked cuts`, `error-driven split`).

#### Slide 3: Three tensions make fitting hard | Speaker 1 | `0:20`
- Preview the three panels. Click to compare the curved dog and the flat sofa faces.
- Click to highlight the short tail in crimson. Click again to compare one fitted rod primitive with 23 pot primitives.
- Drag any panel to rotate its models. Back reverses the reveals.

#### Slide 4: Our Primitive — Low-Degree SH Star-Domain (`sh_primitive.py`, `sh_basis.py`) | Speaker 1 | `0:45`
- **Purpose:** Introduce our primitive early (page 4 of 14): its mathematical representation, its parameter count, and how it plugs into ResFit's world-unit loss.
- **Key points:**
  - **Star-shaped solid in a local affine frame:** `x_loc = Rᵀ(x − t) / s`, `ρ = ‖x_loc‖`, `d = x_loc / ρ`, radius `r(d) = exp(clamp(Σ_{l=2..L} Σ_m c_lm Y_lm(d), ±3))`. Exponential clamping guarantees a valid, non-self-intersecting solid for any coefficients; `c = 0` is an exact ellipsoid.
  - **Compact parameterization:** degrees `l = 0, 1` are omitted (redundant with scale `s` and translation `t`). Minimal count is `9 + (L+1)² − 4` = **21 floats (`L=3`)** or **30 floats (`L=4`)** (6D rotation used during optimization for smooth gradients).
  - **Pole-free Cartesian real SH (`sh_basis.py`):** Legendre recurrence directly on unit vectors `(x, y, z)` (no `atan2` singularities); orthonormal to max |Gram − I| = `1.4e-7` (`L=3`) and `4.8e-7` (`L=6`) on 200k Fibonacci points.
  - **World-unit ray SDF & free explicit mesh:** `f(x) = ‖x − t‖ · (1 − r/ρ) = ‖s ⊙ d‖ · (ρ − r)` has exact sign and zero set, plugging directly into ResFit's occupancy `sigmoid(−tanh(k f) · k)` (`k` annealed 10 → 15). Mapping Fibonacci sphere vertices `d → t + R(s ⊙ r(d)d)` gives a watertight mesh with fixed connectivity.
- **Visual / On-screen layout:**
  - Deck (done): left, a live 3D SH primitive in its wire grid with the buttons `c=0`, `ℓ≤2`, `ℓ≤3`, `ℓ≤4` and `wire` (`data-vp="shMorph"`; the fitted `dog` primitive with the strongest degree-3 terms). Right, a card that changes with the clicks: Beat 0 and `(click)` Beat 1 show `./assets/sh-primitive-construction.jpg` while degrees 2, 3, 4 switch on; `(click)` Beat 2 shows `./assets/sh-parameters-per-primitive.png`, `9+21 = 30 floats`, and the `Y_ℓm basis` button (opens `./assets/sh-basis-pyramid.jpg`).
  - Top (full width): **Ready asset** `./assets/sh-primitive-construction.jpg` — 4-step construction strip (1 all SH coefficients = 0, unit sphere → 2 add SH degrees 2..4 → 3 scale by `s` → 4 rotate by `R`, move to `t`), with the `log r(d)` colorbar.
  - Bottom left: Clean equation block (`x_loc`, `r(d)`, `f(x)`).
  - Bottom right: **Ready asset** `./assets/sh-parameters-per-primitive.png` — parameter bar for `L = 4`: 9 affine frame (`3 t + 3 R + 3 s`) + 21 SH shape (`l=2`: 5, `l=3`: 7, `l=4`: 9) = 30, with `n_params(L) = 9 + (L+1)² − 4` and the note on omitted `l = 0, 1` and 6D rotation / `log s` storage. It replaces the hand-made parameter budget breakdown.
  - Compact inset: **Ready asset** `./assets/sh-basis-pyramid.jpg` — real SH `Y_lm` pyramid, degrees 0..4 (`l = 0, 1` grey/unused; `l = 2, 3, 4` in red `Y > 0` / blue `Y < 0`). If Slide 4 gets visually dense, move it to Backup B2 at full size.
  - *(Optional)* Degree progression strip on `peanut` and `cube` sanity shapes (`sh_fitting/tests/sanity_fits.py`), for Backup B2 if not here. `[TODO]`
- **Handoff cue (Speaker 1 → Speaker 2):** *"With the problem and our primitive clear, Speaker 2 will show the pipeline that fits these primitives to parts: exact volumetric part SDFs and cut-face masks."*

---

### Speaker 2 — Pipeline, Part SDFs & Cut-Face Masks (`2:30`)

#### Section Index Reminder 1 → 2 | Speaker 1 → Speaker 2 | `0:05`
- **Purpose:** Mark Part 1 complete and announce Part 2 during the speaker handoff.
- **On-screen layout:** `[✓ 1 Problem & Primitive]` → **`[▶ 2 Part SDFs & Masks]`** → `[3 SH Fitting]` → `[4 Results]`

#### Slide 5: System Overview — Three-Stage Pipeline & Borrowed-vs-Original Scope | Speaker 2 | `0:45`
- **Purpose:** Show the end-to-end architecture that fits the Slide 4 primitive to parts, and make borrowed-vs-original attribution transparent.
- **Key points:**
  - **Core idea (`sh_fitting`):** turn **PartField** into a hierarchical volumetric part tree, fit one low-degree **spherical-harmonic (SH)** star-domain primitive per part with don't-care cut masks, split parts adaptively by fit quality, and refine the union jointly.
  - **Stage 1 (`part_sdf/` — ours, wrapping unmodified `PartField`):** mesh cleanup + dense 128³ signed distance field (SDF) → PartField triplane features → 39-node Ward merge tree (`K_max = 20`) → per-node volumetric SDFs.
  - **Bridge experiment (`tools/partwise_resfit.py` + `superfit` fork `0e58a63`):** adds a 57-line `care_mask` don't-care hook into ResFit to test fixed-K part-wise fitting before introducing our own primitive.
  - **Stage 2 (`sh_fitting/` — 100% ours, importing SuperFit helpers):** PCA ellipsoid init → batched masked per-part SH fitting → adaptive IoU + surface-coverage split → optional hard-min joint refinement; all methods evaluated in SuperFit's `[-0.9, 0.9]` frame with `eval_shape`.
- **Visual / On-screen layout:**
  - Deck (done): left, three stage cards `part_sdf/` → `care_mask` → `sh_fitting/` (blue = our code, red = fork); right, the live 3D `dog` (`data-vp="pipeline"`) that changes with the clicks: mesh → coloured parts → parts apart → SH primitives joined, then `0.9654 IoU` / `127 s`.
  - Full-width pipeline diagram (`dog_pipeline.png` layout, noting `dog` `SH-L4_refine`: 12 prims, IoU 0.9654 in 127 s vs. ResFit 16 prims, 0.9500 in 265 s) with color-coded badges: *Blue = Unmodified upstream (`PartField`, `SuperFit` eval/sampling)*, *Amber = Minimal fork hook (`superfit` `care_mask.py`)*, *Green = Original code (`part_sdf/`, `sh_fitting/`, `tools/`)*.
  - `[TODO]` Generate `outputs/sh_fitting/figures/dog_pipeline.png` and overlay ownership badges.

#### Slide 6: PartField Feature Tree → Exact Volumetric Part SDFs (`part_sdf/`) | Speaker 2 | `0:50`
- **Purpose:** Detail how `part_sdf/` builds clean, exact-surface volumetric part SDFs from messy input meshes in ~35 seconds.
- **Key points:**
  - **Stage 0 (`geometry.py`):** merges duplicate vertices/faces, splits long edges (> 0.05; `rod` 48 → 23.8k faces, geometry unchanged), and computes an exact 128³ SDF via `libigl`. Handles non-watertight triangle soups (`sofa`: 267k faces, winding number ≈ 0, 23.7k buried faces) by falling back to flood fill + orientation-free probing.
  - **Stages 1–2 (`encoder.py`, `tree.py`):** splits PartField's `encode()` and `query()` to save fp16 `part_planes` (1×3×448×128×128), then runs Ward agglomerative clustering over face adjacency (`mst`) to store the full 39-node binary merge tree (`K_max = 20`).
  - **Stages 3–4 (`volume.py`):** propagates outer-surface leaf labels inward by 26-connected geodesic Dijkstra (default; public `model_objaverse.ckpt` lacks interior supervision, giving only 0.51–0.83 interior agreement with feature cosine), then sets `sdf_part = max(sdf_source, sdf_region)` so the outer surface stays sub-voxel exact.
  - **Verified validation (all 5 shapes):** 0 unlabelled/multi-labelled inside voxels, 0 floating components, 0 parent-union mismatches, surface |err| = 0.005–0.030 voxels, runtime 31–42 s/shape.
- **Visual / On-screen layout:**
  - Six clickable stages advance with the talk or the arrow keys above a full-width, draggable 3D dog.
  - The dog rotates in a 128³ cage, takes on eight surface labels, then opens along x = 0.07 to reveal boundary seeds and a looping geodesic fill.
  - Node 29 appears against the wireframe dog with SDF contours and a crimson neck cut, then all eight closed solids spring apart.
  - The active caption sits beside the validation chips for 0 errors, 0.005–0.030 vox and 31–42 s. The legend appears only for node 29.

#### Slide 7: Cut-Face Don't-Care Masks in SuperFit (`care_mask.py`) | Speaker 2 | `0:50`
- **Purpose:** Explain the don't-care region formulation and our minimal hook inside the `superfit` fork (`0e58a63`).
- **Key points:**
  - **Key insight:** because the final assembly is the union of all parts, a part's primitives may overhang into neighboring parts' interiors for free; only the outer surface and exterior space constrain it.
  - **Don't-care rule (margin `τ = 1` PartField voxel):**
    - Occupancy samples (`kind="occ"`): ignore where `T(p) < -τ` and `R(p) > 0` (inside shape, beyond the cut).
    - Target-surface samples (`kind="surf"`): ignore where `T(p) < -τ` (points on internal cut faces).
  - **Lesson from v1 bug:** using `R(p) > -τ` on occupancy left a `τ`-thick unclaimed gap at every cut (hollow pockets on 18% of the `sofa` K=8 surface); enforcing `R(p) > 0` closed those gaps.
  - **Minimal fork (`superfit` `feat/part_wise`, commit `0e58a63`, +57/-2 lines):** `care_mask.py` registers an optional predicate checked in `fast_opt.py` (grid/surface/adjacent losses & early-stop IoU) and `eval_tools.py` (`get_recon_measure` pruning/acceptance); zero behavior change when unset.
- **Visual / On-screen layout:**
  - 2D cross-section diagram of a two-part cut showing the 3 label zones: *Part k interior (target = 1)*, *Outside whole shape (target = 0)*, *Neighbor interior + cut face (don't-care = ignored)*. `[TODO]`
  - **Ready reference:** Panel 5 of `./assets/mesh-to-part-sdfs-dog.jpg` already shows the pink cut face (don't care) of `dog` node 29 on a real SDF slice; crop it as the real-data example beside the clean 3-zone schematic.
  - Side callout box showing the 3 touched SuperFit files (`care_mask.py`, `fast_opt.py`, `eval_tools.py`) + the v1 gap vs. fixed `R(p) > 0` comparison. `[TODO]`
- **Handoff cue (Speaker 2 → Speaker 3):** *"The mask lets a part overhang into its neighbours for free. Speaker 3 will test it inside ResFit on fixed cuts, and then fit our SH primitives with an adaptive split."*

---

### Speaker 3 — Fixed-Cut Lesson, Optimization & Adaptive Split (`2:30`)

#### Section Index Reminder 2 → 3 | Speaker 2 → Speaker 3 | `0:05`
- **Purpose:** Mark Parts 1–2 complete and announce Part 3 during the speaker handoff.
- **On-screen layout:** `[✓ 1 Problem & Primitive]` → `[✓ 2 Part SDFs & Masks]` → **`[▶ 3 Fitting & Split]`** → `[4 Results]`

#### Slide 8: Part-Wise ResFit Findings — Masks Win, Fixed Cuts Bloat | Speaker 3 | `0:45`
- **Purpose:** Present the controlled part-wise ResFit results and show how they directly motivate our SH primitive + adaptive split design.
- **Key points:**
  - **Don't-care beats plain in 10/10 runs** (5 shapes × `K ∈ {4, 8}`) on IoU, BiSurfIoU, and CD, using fewer primitives in 8/10 runs (e.g., `dog` K8: 49 vs. 70 prims; interior seam-gap surface drops from 3–15% to ≤ 1.6%).
  - **vs. whole-shape ResFit:** K8 don't-care improves IoU on `hand` (0.9301 → 0.9554) and `dog` (0.9500 → 0.9623) and ties on `pot` (0.9634 → 0.9642), **but explodes primitive count by 2–4×** (`dog` 16 → 49, `hand` 12 → 46, `pot` 19 → 55) and runtime by 1.6–2.2× (`dog` 265 → 580 s, `hand` 266 → 460 s, `pot` 332 → 524 s).
  - **Budget control (`whole-lessparsim`):** relaxing ResFit parsimony matches or beats K4 don't-care on `dog` (0.9664 @21 vs. 0.9634 @27) and `pot` (0.9675 @25 vs. 0.9627 @33) with fewer primitives.
  - **Two takeaways:** (1) cut-face don't-care masking is essential; (2) fixed-K cuts waste primitives whenever every part pays ≥ 1 primitive—we need an **adaptive tree cut** and a **more expressive organic primitive**.
- **Visual / On-screen layout:**
  - Deck (done): bar chart from `tools/PARTWISE_RESFIT.md` for `dog`, `hand`, `pot` (the organic shapes; no `rod`) across `whole`, `K8 plain`, and `K8 dontcare`: IoU@128 first, `(click)` `#prims`, `(click)` the `Next: adaptive SH split` card.
  - `[TODO]` Add 1-row visual strip of `hand` (`whole` vs. `K8 plain` vs. `K8 dontcare`) via `tools/render_compare.py`.

#### Slide 9: Initialization, Masked Per-Part Fitting & Degree Schedule (`init.py`, `fit.py`) | Speaker 3 | `0:50`
- **Purpose:** Explain how K primitives are initialized and optimized in parallel on masked part targets.
- **Key points:**
  - **Interior-safe PCA init (`init.py`):** center `t` uses the part centroid if deep inside (`sdf_part ≤ ½` of deepest point), otherwise the deepest interior voxel; axes `R` and scales `s = √(5λ)` come from interior-voxel PCA (`c = 0` ellipsoid).
  - **Batched masked occupancy loss (`fit.py`):** all `K` parts fit in one GPU batch using the exact don't-care rule (1 = inside part `k`, 0 = outside whole shape, ignored = other parts).
  - **ResFit loss reused with one targeted fix:** `2·occMSE(grid) + 2·occMSE(surf-adj) + 1·f(surf)²` with curvature weights `(1 + curv)` and BIDIR surface sampling (25% predicted surface, renewed every 100 iters). We add `band_keep_positive` so a single initial ellipsoid is not ignored by ResFit's `sdf ≤ 0.05` band when growing into distant part tips.
  - **Coarse-to-fine degree schedule + regularizers:** unlock affine → `l ≤ 2` → `l ≤ 3` (→ `l ≤ 4`), 250 Adam steps/stage (`lr = 0.01`), newly unlocked coeffs zero-masked; regularize smoothness `1e-4 · Σ l(l+1) c²` and center containment `10 · relu(sdf_part(t))`.
- **Visual / On-screen layout:**
  - Left: Masked label slice of one `dog` part (1 / 0 / don't-care, from `pipeline_figure.py::label_slice`) + PCA ellipsoid init overlay. `[TODO]`
  - Right: Stage timeline bar (`Affine 250 iters → l≤2 250 iters → l≤3 250 iters → l≤4 250 iters`) with loss & regularizer terms underneath.

#### Slide 10: Adaptive Tree Splitting & Joint Union Refinement (`split.py`, `fit.py`) | Speaker 3 | `0:50`
- **Purpose:** Show how fitting-aware splitting replaces fixed cuts, catches thin protrusions, and closes seams in joint refinement.
- **Key points:**
  - **Top-down adaptive split (`split.py`):** start at the tree root (1 primitive); split a part if **part IoU < 0.8** OR **surface coverage < 0.95** (fraction of outer-surface samples within `0.05` of the explicit primitive mesh).
  - **Why surface coverage matters:** thin protrusions (e.g., `dog` tail and snout) barely affect volumetric IoU but dominate Chamfer distance (adding coverage cut `dog` CD from `1.5179` to `0.0871`).
  - **Hybrid PartField + geometric fallback & collapse:** split along PartField children first; below `K_max = 20` (or empty children), split by **2-means bisector plane** (`sdf_child = max(parent, ±plane)`). Drop nodes `< 0.2%` volume; undo any split whose children fail to beat parent IoU by `≥ 0.02`; cap budget at `24` primitives.
  - **Joint union refinement (`--refine`, Step E):** optimize all kept primitives jointly against the whole shape through ResFit's hard-min union (`200` iters, `lr = 0.002`, `k = 15`), closing seams for ~10–25 s without adding primitives.
- **Visual / On-screen layout:**
  - Left: `dog` PartField tree annotated with the exact nodes kept by `SH-L4_refine` (`tools/render_part_tree.py ... --run outputs/sh_fitting/dog_L4_refine`, showing PartField splits + any `+n plane-cut pieces`). `[TODO]`
  - Right: Before-vs-after joint refinement zoom on `dog` or `sofa` seams (`L4` → `L4_refine`, +0.007 to +0.015 IoU). `[TODO]`
- **Handoff cue (Speaker 3 → Speaker 4):** *"Now that we have the full SH representation, adaptive split rule, and joint refinement, Speaker 4 will present our quantitative benchmarks, the live visual comparison of all five shapes, ablations, and honest failure cases."*

---

### Speaker 4 — Benchmarks, 5-Shape Visuals, Ablations & Limitations (`2:45`)

#### Section Index Reminder 3 → 4 | Speaker 3 → Speaker 4 | `0:05`
- **Purpose:** Mark Parts 1–3 complete and announce Part 4 during the speaker handoff.
- **On-screen layout:** `[✓ 1 Problem & Primitive]` → `[✓ 2 Part SDFs & Masks]` → `[✓ 3 Fitting & Split]` → **`[▶ 4 Results & Limits]`**

#### Slide 11: Main 5-Shape Benchmark — Three Accuracy Metrics, Baseline & SOTA | Speaker 4 | `0:45`
- **Purpose:** Report the complete numbers on all 5 course shapes under SuperFit's exact evaluation code, with three fitting-accuracy metrics (IoU@128, BiSurfIoU, CD@2048), first against our chosen baseline and then against the state of the art.
- **Key points:**
  - **Chosen baseline (random ellipsoids, `sh_fitting/random_baseline.py`):** randomly initialised ellipsoids fitted jointly to the whole shape, with no segmentation and no split, and as many of them as our run has primitives. `SH-L4_refine` beats it on the 5-shape mean of all three accuracy metrics: IoU **0.9434 vs. 0.8725** (+0.071), BiSurfIoU **0.8752 vs. 0.7588** (+0.116), CD **0.0797 vs. 0.1710** (−53%), and on all three metrics on 4/5 shapes (`dog`, `hand`, `pot`, `sofa`).
  - **Honest exception (`rod`):** with one primitive each, we win IoU (0.9119 vs. 0.8773), but the ellipsoid wins BiSurfIoU (0.8367 vs. 0.8217) and CD (0.0554 vs. 0.1010).
  - **vs. SOTA (whole-shape ResFit, CVPR 2026 Oral):** we win `dog` (**0.9654 vs. 0.9500** IoU, **0.9071 vs. 0.8635** BiSurfIoU, **12 vs. 16** prims), use half the primitives on `hand` (**6 vs. 12**), and are **1.7×** faster on the mean (120 s vs. 201 s). ResFit keeps the better mean accuracy (IoU 0.9587 vs. 0.9434, BiSurfIoU 0.9106 vs. 0.8752, CD 0.0621 vs. 0.0797) and wins `rod` and `sofa` clearly.
  - **Fairness note:** ResFit-lessparsim matches `SH-L4_refine` on `dog` (0.9664) with fewer floats (314 vs. 360) but takes 613 s (4.8× slower).
- **Visual / On-screen layout (done):**
  - Header: `5-shape benchmark` and a 2-way toggle `vs. Baseline (Random ellipsoids)` | `vs. SOTA (ResFit)`.
  - One table, two rows per shape (the compared method above, `SH-L4_refine` below) plus a bold **Mean** row; values shown with 3 decimals; the better value of each pair is bold on a tint (blue when our run wins, grey when the other method wins).
  - Click steps (2 beats; the header buttons select the same views):
    - Beat 0 `vs. Baseline (Random ellipsoids)`: columns `IoU↑`, `BiSurf↑`, `CD↓`, `#P`, `Time↓`.
    - `(click)` Beat 1 `vs. SOTA (ResFit)`: columns `IoU↑`, `BiSurf↑`, `CD↓`, `#P`, `Time↓`.
  - Exact numbers from `sh_fitting/RESULTS.md` (2026-12-12, single seed; random ellipsoids: 2026-12-15, mean of 3 seeds, overlap not logged):

| Shape | Method | IoU@128 | BiSurfIoU | CD@2048 | #Prims | Overlap | Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| **dog** | Random ellipsoids | 0.9037 | 0.7809 | 0.1332 | 13 | – | 23 |
| **dog** | ResFit | 0.9500 | 0.8635 | 0.0809 | 16 | 0.227 | 265 |
| **dog** | SH-L4_refine | **0.9654** | **0.9071** | 0.0833 | 12 | 0.377 | 127 |
| **hand** | Random ellipsoids | 0.8002 | 0.6711 | 0.2273 | 6 | – | 15 |
| **hand** | ResFit | **0.9301** | **0.8739** | **0.0452** | 12 | 0.285 | 266 |
| **hand** | SH-L4_refine | 0.9209 | 0.8521 | 0.0467 | **6** | 0.338 | 71 |
| **pot** | Random ellipsoids | 0.9006 | 0.7598 | 0.3240 | 22 | – | 28 |
| **pot** | ResFit | **0.9634** | **0.9023** | **0.0718** | 19 | 0.060 | 332 |
| **pot** | SH-L4_refine | 0.9607 | 0.8946 | 0.0799 | 24 | 0.460 | 236 |
| **rod** | Random ellipsoids | 0.8773 | 0.8367 | 0.0554 | 1 | – | 7 |
| **rod** | ResFit | **0.9705** | **0.9465** | **0.0308** | 1 | 0.000 | 49 |
| **rod** | SH-L4_refine | 0.9119 | 0.8217 | 0.1010 | 1 | 0.000 | 13 |
| **sofa** | Random ellipsoids | 0.8808 | 0.7453 | 0.1150 | 10 | – | 35 |
| **sofa** | ResFit | **0.9795** | **0.9666** | **0.0820** | 9 | 0.036 | 94 |
| **sofa** | SH-L4_refine | 0.9583 | 0.9004 | 0.0877 | 13 | 0.545 | 151 |
| **Mean** | Random ellipsoids | 0.8725 | 0.7588 | 0.1710 | 10.4 | – | 22 |
| **Mean** | ResFit | **0.9587** | **0.9106** | **0.0621** | 11.4 | 0.122 | 201 |
| **Mean** | SH-L4_refine | 0.9434 | 0.8752 | 0.0797 | 11.2 | 0.344 | 120 |

  - Mean check (sum of the five shapes ÷ 5): Random ellipsoids IoU 4.3626 → 0.8725, BiSurfIoU 3.7938 → 0.7588, CD 0.8549 → 0.1710, prims 52 → 10.4, time 108 s → 22 s. `SH-L4_refine` IoU 4.7172 → 0.9434, BiSurfIoU 4.3759 → 0.8752, CD 0.3986 → 0.0797, overlap 1.720 → 0.344, time 598 s → 120 s, prims 56 → 11.2. `ResFit` IoU 4.7935 → 0.9587, BiSurfIoU 4.5528 → 0.9106, CD 0.3107 → 0.0621, prims 57 → 11.4, time 1006 s → 201 s. The deck computes the Mean row from the per-shape rows.

#### Slide 12: All 5 Shapes — Original vs. Reconstructed (Live 3D) | Speaker 4 | `0:40`
- **Purpose:** Give clear visual evidence on all five course shapes at once: every original mesh directly above its reconstruction, in live 3D, so the audience can compare shape by shape from any angle.
- **Key points:**
  - **Organic multi-part shapes (`dog`, `hand`, `pot`):** SH primitives wrap smoothly around limbs, torso, and head (`dog`), palm and fingers (`hand`), and body, neck, and handles (`pot`); each part gets its own primitive.
  - **Flat-face contrast (`rod`, `sofa`):** a low-degree SH rounds flat faces and sharp edges (`rod`: one capsule-like primitive; `sofa`: rounded seat, backrest, and armrests), where ResFit's SuperFrusta keep sharp edges.
  - **Data on screen:** the bundled live fits in `assets/meshes/` are full-budget `--geometric_only --L 4 --refine` runs (no PartField checkpoint on the render machine), so their counts differ from the `SH-L4_refine` rows of Slide 11: `dog` IoU 0.970 / 17 prims, `hand` 0.924 / 12, `pot` 0.951 / 23, `rod` 0.926 / 1, `sofa` 0.957 / 17 (70 primitives in total). The `dog` fit uses a higher primitive budget and tighter split thresholds (`--max_prims 20 --threshold 0.90 --cov_threshold 0.98`) than the other four.
- **Visual / On-screen layout (done, live WebGPU with WebGL2 fallback):**
  - Header: title `All 5 shapes: original vs. reconstructed` and a 3-button toggle (`Union mesh` | `SH primitives` | `Explode 3D`).
  - Main stage: one borderless canvas (`data-vp="compareAll5"`) with a 5-column × 2-row grid. Columns: `dog`, `hand`, `pot`, `rod`, `sofa`. Row 1 `Original` (ink-silver meshes), Row 2 `Reconstructed`, directly under its original. Every cell has its own floor grid and contact shadow.
  - One shared camera (yaw, pitch, zoom) for all 10 cells: a drag anywhere on the canvas turns all 10 views together.
  - Caption strip under the canvas, aligned to the 5 columns: shape name, IoU, and primitive count (`dog · 0.970 · 17p`, `hand · 0.924 · 12p`, `pot · 0.951 · 23p`, `rod · 0.926 · 1p`, `sofa · 0.957 · 17p`), and one small note (`L=4 · geometric-only live fits · drag to orbit all 10`). At most 45 words on the slide.
  - Click steps (3 beats, the header buttons select the same beats):
    - Beat 0 `Union mesh`: Row 2 shows the union mesh of each fit in blue; all 10 views turn together.
    - `(click)` Beat 1 `SH primitives`: Row 2 changes to the fitted `L=4` SH primitives (blue and red tints, evaluated in the vertex shader); the camera moves to a three-quarter view from above.
    - `(click)` Beat 2 `Explode 3D`: all 70 SH primitives of the five shapes move apart at the same time.

#### Slide 13: Ablations — What Actually Drives Accuracy? | Speaker 4 | `0:35`
- **Purpose:** Isolate each design component's measured effect across all 5 shapes, including honest negative/mixed findings.
- **Key points:**
  - **Surface coverage criterion is critical:** removing it (`SH-iou_only`) drops thin protrusions—`dog` CD explodes **0.0871 → 1.5179** (IoU 0.9497 → 0.8584) and `hand` CD jumps **0.0517 → 0.2715**.
  - **Adaptive split beats fixed K=8 cut (`SH-no_split_K8`) on 4/5 shapes** (e.g., `sofa` 0.9382 vs. 0.7861, `dog` 0.9497 vs. 0.8894, `pot` 0.9185 vs. 0.8732); `rod` is the exception (fixed K8 hits 0.9725 @8 prims vs. adaptive 0.8831 @1 prim because the 0.8 threshold accepts 1 rounded prism).
  - **Degree `L=3 → 4` and joint refinement both help consistently:** `L=4` lifts IoU on all 5 shapes (`+0.003` `dog` to `+0.029` `pot`); `--refine` adds `+0.007` to `+0.020` IoU across every shape for ~10–25 s.
  - **Honest surprises:** (1) **PartField vs. `geometric_only` (2-means only)** is mixed—PartField wins on `hand` (0.899 vs. 0.873) and `sofa` (0.938 vs. 0.918), loses on `dog` (0.950 vs. 0.958) and `pot` (0.919 vs. 0.936); (2) **PCA init ≈ random init** at fixed K=8 (within noise everywhere), showing masked per-part optimization is easy.
- **Visual / On-screen layout:**
  - Grouped bar chart (or compact 6-row ablation matrix) across `dog`, `hand`, `pot`, `sofa`, `rod` comparing `SH-default`, `SH-L4`, `SH-L4_refine`, `SH-iou_only`, `SH-no_split_K8`, and `SH-geometric_only`. `[TODO]`
  - Inset visual: `dog` `SH-iou_only` (missing tail/snout, CD 1.52) vs. `SH-default` (CD 0.087). `[TODO]`

#### Slide 14: Honest Limitations, Failure Cases & Unseen-Model Readiness | Speaker 4 | `0:40`
- **Purpose:** State clear failure modes, open engineering gaps, and concrete readiness for unseen test shapes.
- **Key points:**
  - **Geometric limitation (band-limited SH):** flat faces and sharp creases need high SH degree; `rod` (octagonal prism) caps at 0.912 IoU (vs. 0.971 for 1 SuperFrustum), and the cube sanity test caps at 0.77 (`L=3`) / 0.89 (`L=4`, pillow-shaped).
  - **High primitive overlap (0.3–0.7 vs. ResFit 0.00–0.29):** don't-care overhangs and the lack of ResFit's SDF parsimony loss allow heavy neighbor overlap; `L=4` also uses 30 floats/prim (~2× SuperFrustum's ~15).
  - **Methodological gaps (`RESULTS.md`):** single-seed runs (ResFit seed noise ~0.01 IoU); no equal-float-budget ResFit sweep yet; fixed split threshold (`0.8`) instead of a cost-aware rule (IoU gain per added float).
  - **Unseen-shape pipeline & takeaway:** one command (`python run.py --obj new.obj --L 4 --refine`) runs PartField (~35 s) + fitting (~1–4 min) with default hyperparameters; cold-start `--obj` path exists in code (`ensure_partfield`) and needs one end-to-end smoke test before demo day.
- **Visual / On-screen layout:**
  - Left: Failure-case visuals — `rod` (1 rounded SH prism vs. sharp SuperFrustum) + `cube` sanity fit (`L=3` vs. `L=4`) + overlap cutaway (`sofa` or `pot`). `[TODO]`
  - Right: Unseen-shape CLI box + 3-bullet summary takeaway (*Organic parts win in speed & prim count; CAD edges prefer SuperFrusta; hybrid primitive selection is the natural next step*).
- **Closing Index (Part 4 complete / Q&A) | `0:00`, last beat of Slide 14:** the progress strip switches to all parts complete — `Part 1 ✓ · Part 2 ✓ · Part 3 ✓ · Part 4 ✓ → Q&A`.

---

## Backup Q&A Slides *(Excluded from `10:00` Main Clock)*

### Backup Slide B1: Borrowed-vs-Original Attribution & Unseen-Shape Path | Q&A Backup
- **Purpose:** Answer instructor questions on code provenance, licensing, and how unseen shapes run end-to-end without tuning.
- **Key points:**
  - **Unmodified upstream:** `PartField/` (NVIDIA non-commercial research license; `model_objaverse.ckpt`), `superfit/` evaluation, sampling, curvature weights, and FlexiCubes meshing (MIT license; imported, never copied into `sh_fitting/`).
  - **Minimal fork (`superfit`, branch `feat/part_wise`, commit `0e58a63`):** only 4 files (+57/-2 lines) adding `care_mask.py` and `[partwise-dontcare]` hooks in `fast_opt.py` and `eval_tools.py` plus a 1-line import fix in `mesh_to_assembly.py`.
  - **100% original code:** `part_sdf/` (mesh cleanup, orientation-free SDF, triplane split, geodesic interior propagation, part SDFs, validation), `sh_fitting/` (Cartesian SH basis, ray-SDF primitive, PCA init, batched masked optimizer, adaptive split + 2-means fallback, joint refinement, unit/sanity tests), and `tools/` (part-wise ResFit driver, multi-view & tree renderers).
  - **Unseen-shape command:** `cd sh_fitting && python run.py --obj <path/new.obj> --L 4 --refine --tag unseen` auto-detects optional sibling `voxel_and_sdf.npz`, invokes `ensure_partfield()` (~35 s on RTX 5070 Ti), fits in 1–4 min, and outputs `full_mesh.obj`, `primitive_XX.obj`, `primitives.npz`, and `summary.json`.
- **Visual / On-screen layout:**
  - Two-column attribution table (Upstream / Minimal Fork / Original) + exact unseen-shape command block and output directory schema.

### Backup Slide B2: Deep-Dive Q&A — Sanity Tests, Hyperparameters & Seed Variance | Q&A Backup
- **Purpose:** Pre-answer technical follow-ups on mathematical correctness, non-star shapes, hyperparameters, and statistical noise.
- **Key points:**
  - **Sanity tests (`sh_fitting/tests/sanity_fits.py`, `L=4`, 100 iters/stage):**
    - Sphere: eval IoU `0.998` (`c ≈ 0`, `s = (0.600, 0.600, 0.599)`).
    - Rotated ellipsoid: eval IoU `0.999` (recovered in affine stage).
    - Peanut (star-shaped): train IoU jumps `0.701 → 0.830 → 0.977` as `l=2, 3` unlock (eval `0.977`).
    - Cube (flat faces): train IoU `0.771` (`l≤3`) → `0.899` (`l≤4`), eval `0.892` (pillow corners).
    - Non-star U-shape: single primitive fails at eval `0.386`; `test_split.py` triggers 2-means splits → 8 primitives at `0.862`.
  - **Fixed default hyperparameters (not tuned per shape):** `L = 3` (default) / `L = 4` (best), 250 iters/stage, `lr = 0.01`, `λ_smooth = 1e-4`, IoU split threshold `0.8`, coverage threshold `0.95 @ 0.05`, collapse margin `0.02`, `max_prims = 24`, refine `200` iters at `lr = 0.002`.
  - **Seed variance & sampling bug:** all logged runs use one seed (`seed = 0`); earlier ResFit reruns shifted IoU by `~0.01`, so gaps `< 0.01` are treated as ties. On part-wise ResFit, a stochastic pruning drop on `dog` K8 (measure `0.91 → 0.43`) was fixed with a deterministic fallback.
  - **Why not mix SH + SuperFrustum per part?** Planned next step: run a cost-aware selector (IoU gain per float, BIC/MDL style) to pick SuperFrustum on planar/CAD parts (`rod`, `sofa`) and SH on organic parts (`dog`, `hand`).
- **Visual / On-screen layout:**
  - Left: Sanity-test 5-row table (`sphere`, `ellipsoid`, `peanut`, `cube`, `U-shape`).
  - *(Optional)* Full-size `./assets/sh-basis-pyramid.jpg` if it does not fit Slide 4.
  - Right: Default hyperparameters card + planned hybrid/cost-aware upgrade bullet list.

---

## Missing Assets / Pre-Talk Checklist (Before Tuesday Dec 15)

The repository currently tracks source code and result tables, while `outputs/` is gitignored and absent in this checkout. Complete these items on the GPU machine before finalizing the slide deck:

### Ready Assets (`deliverables/slides/assets/`)

| File | Content | Target Slides |
|---|---|---|
| `./assets/mesh-to-part-sdfs-dog.jpg` | 6-step mesh → part SDFs walk-through (`dog`, 8-part cut) | Slide 6 (main); Slide 7 (Panel 5, cut face) |
| `./assets/sh-primitive-construction.jpg` | 4-step SH primitive construction with `log r(d)` colorbar | Slide 4 |
| `./assets/sh-parameters-per-primitive.png` | Parameters per primitive, `L = 4` (9 + 21 = 30) | Slide 4 |
| `./assets/sh-basis-pyramid.jpg` | Real SH `Y_lm` pyramid, degrees 0..4 | Slide 4 (button), and Backup B2 |

### Open Items

1. **Generate per-primitive meshes for visual renders (`[TODO]` — Slides 1, 13, 14; Slide 12 is done as a live 3D comparison and needs no render sheet):**
   - `sh_fitting/run_sweep.sh` passed `--no_prim_meshes`, so `primitive_XX.obj` files are needed for `tools/render_compare.py`.
   - Re-run `SH-L4_refine` (all 5 shapes) and `dog_iou_only` without `--no_prim_meshes`, then render multi-view comparison sheets (`tools/render_compare.py`) for `ResFit` vs. `SH-L4_refine` on `dog`, `hand`, `pot`, `sofa`, and `rod`.
2. **Generate pipeline & tree figures (`[TODO]` — Slides 5, 9, 10; Slide 6 tree inset is optional; Slide 2 is done as a live 3D `dog` and needs no render):**
   - Pipeline overview figure: `cd sh_fitting && python tools/pipeline_figure.py --shape dog` → `outputs/sh_fitting/figures/dog_pipeline.png` (~4 min).
   - The `dog` exploded part SDFs for Slide 6 are done (`./assets/mesh-to-part-sdfs-dog.jpg`). The `rod` PartField strip sheet is no longer needed: Slide 2 does not use the `rod`.
   - Annotated PartField tree: `python tools/render_part_tree.py outputs/partfield_sdf/dog dog_tree.png --run outputs/sh_fitting/dog_L4_refine`.
   - Part-wise ResFit plain vs. don't-care visual: `tools/render_compare.py` on `hand` (`whole`, `K8_plain`, `K8_dontcare`) and `sofa` (`v1gap` vs. fixed `K8_dontcare` if still cached).
3. **Generate diagrams, plots & sanity renders (`[TODO]` — Slides 7, 13, 14; Slides 1 and 4 are done):**
   - Plot ablation grouped bar chart from `sh_fitting/RESULTS.md` (`default`, `L4`, `L4_refine`, `iou_only`, `no_split_K8`, `geometric_only`).
   - Draw clean 2D schematic of the don't-care cut-face mask (`T(p) < -τ`, `R(p) > 0`) for Slide 7 (the real-data cut face is done: Panel 5 of `./assets/mesh-to-part-sdfs-dog.jpg`; the deck uses the Manim animation `cutface_dontcare.mp4`).
   - *(Optional)* Render `peanut` and `cube` degree progression (`l ≤ 1..4`) from `sh_fitting/tests/sanity_fits.py --L 4`. The Slide 4 primitive, parameter, and basis figures are done (see Ready Assets).
4. **Verification runs recommended before Q&A (`[TODO]` — Slide 14 & Backup B1/B2):**
   - **Cold-start unseen-shape smoke test:** test `python sh_fitting/run.py --obj <unseen.obj> --L 4 --refine --tag smoke` on a mesh with *no* cached `outputs/partfield_sdf/<name>/` to confirm `ensure_partfield()` succeeds end-to-end.
   - *(Optional if GPU time permits)* Run 2–3 extra seeds on `dog`/`hand` (`SH-L4_refine` and `ResFit`) and one equal-float-budget comparison (`--max_prims` matching ResFit's float budget) to strengthen Q&A answers.
5. **Build the section index slides:**
   - Make the 3 Section Index Reminder slides, the closing all-`✓` state on Slide 14, and the persistent progress strip (`1 Problem · 2 Part SDFs · 3 Fitting · 4 Results`) in the deck template (done).
6. **Rehearsal check:**
   - Run one full timed 4-speaker rehearsal against the exact `2:15 / 2:30 / 2:30 / 2:45` (`10:00`) stopwatch splits and verify the three `0:05` section index reminders at the handoffs after Slides 4, 7, and 10.
