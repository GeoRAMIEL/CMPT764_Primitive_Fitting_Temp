# Primitive-Fitting Course Project — Decisions So Far and Segmentation Handoff

Status as of 2026-12-11. This file summarizes a research discussion and hands off the first implementation task (the segmentation pipeline) to a coding session. Facts marked **(verified)** were checked against the papers or by reading the repositories' code; anything marked **(unverified)** still needs checking.

---

## 1. Project context

- **Topic:** fitting parametric primitives to 3D shapes (shape abstraction). The method must outperform a baseline, so the plan is to build on a strong recent method and use a simpler configuration of it (or an older method) as the baseline, not to compete head-on with the state of the art.
- **Main reference:** *Residual Primitive Fitting of 3D Shapes with SuperFrusta* (Ganeshan et al., CVPR 2026 Oral; Brown + Adobe). It contributes a SuperFrustum primitive (8 shape parameters) and ResFit, an unsupervised iterative fitting loop that repeatedly fits primitives to the part of the shape that is still unexplained.
  - Paper: https://arxiv.org/abs/2512.09201
  - Code: https://github.com/BardOfCodes/superfit (MIT license)
- **Evaluation setting:** the professor provided 5 example shapes, each with a mesh (`.obj`), a voxel grid and SDF (`.npz`), and surface points (`.ply`, about 66 KB each). Unseen shapes will be released the day before the presentation, presumably in the same formats. **Consequence:** the pipeline must run on new shapes in minutes, with no per-category training.

---

## 2. Verified facts about the SuperFit repository

### Primitive types (`--ablation N`, set in `superfit/utils/config.py::set_config_ablation`)

| N | Primitive |
|---|---|
| 0 | Default config, no overrides |
| 1 | Cuboid |
| 2 | VarAxisSQ (superquadric) |
| 3 | VarAxisSPP (SuperPrimitive prototype) |
| 4 | VarAxisSG (SuperGeon, 11 params) |
| 5 | SuperFrustum with original CVPR submission settings |
| 6 | SolidSF (used for CSG formulas) |
| 7 | VarAxisSF (SuperFrustum + post-submission improvements) |
| 8 | VarAxisSF with a custom CUDA kernel |

### Reported results (`notes/primitives.md`)

| Primitive | IoU | Chamfer | Mean # primitives |
|---|---|---|---|
| Cuboid | 0.8516 | 0.2952 | 21.2 |
| Superquadric | 0.8496 | 0.9823 | 17.4 |
| SuperFrustum | 0.8868 | 0.2204 | 20.4 |
| SuperGeon | 0.8876 | 0.2347 | 19.4 |

Superquadrics are close on IoU but about 4× worse on Chamfer distance. The notes also mark the superquadric shader as "Inexact".

### Other facts

- **Inputs and evaluation:** fitting takes watertight meshes (`scripts/mesh_to_assembly.py`). Test-set scripts cover Toys4K and PartObjaverse (`scripts/testset_fit_primitives.py`, `scripts/testset_eval.py`). Precomputed assemblies are on Hugging Face. Evaluation uses 128³ voxel IoU and 2048 surface points for CD/EMD.
- **Environment:** PyTorch 2.9.1, CUDA 12.8, cubvh (required for fitting), kaolin; faiss and PartField for semantic metrics. An NVIDIA GPU is required.
- **Union only:** assemblies have no CSG difference. The "subtract" in `superfit/algos/decompose_msd.py` removes already-explained regions from the residual target. Hollow shapes come from SuperFrustum's `onion` parameter.
- **Per-primitive spherical textures:** `superfit/mat_opt/utils.py::recursive_add_spherical_tex` attaches an optimizable spherical RGB grid to each primitive. It is a template for any per-primitive spherical function (e.g., a spherical-harmonics displacement).
- **PartField usage in SuperFit:**
  - *Evaluation* (`--include_semantic`): `superfit/optim/semantic_loss.py` loads PartField (`model_objaverse.ckpt`) through `CustomModel.custom_predict(pts)`. That function normalizes points by their bounding box, builds the triplane and samples features at the same points. `superfit/algos/eval_tools.py` reports NMI, primitive purity and kNN separation. The paper reports IntraPrim and InterPrim metrics.
  - *Experimental loss, unpublished:* `AlgorithmConfig.SEMANTIC_LOSS` (default `False`, alpha 1.0, commented "Hack for now"). It takes per-face part labels (`original_annotations`; the test script loads PartObjaverse instance IDs) and pushes each primitive to cover a single label (`superfit/optim/losses.py::compute_semantic_loss`). It is wired into `compile_function.py` and `fast_opt.py`. A feature-cosine variant (`SemanticLossHolder.get_semantic_loss`) exists but is not called anywhere.
- **The paper argues against segmenting first.** It says methods that commit to a segmentation first rely on a fixed partition, so initial segmentation errors propagate into the final assembly, and that such decompositions ignore what the primitives can represent. ResFit seeds primitives with its own geometric decomposition (MSD) instead. **Our design has to answer this critique** (see §4).
- **Security:** the README warns that `.pkl` files can execute arbitrary code. Only load files from trusted sources.

---

## 3. Ideas explored and their status

| Idea | Status | Notes |
|---|---|---|
| 2×2 grid {Marching-Primitives, ResFit} × {superquadric, SuperFrustum} | Mostly done by others | The ResFit row is already in the repo. The only open cell is Marching-Primitives + SuperFrustum. Swapping primitives alone has low novelty. |
| Spherical-harmonics (SH) detail layer on each primitive | Viable, on hold | Fits superquadrics because they are star-shaped around their center (SuperFrustum's tori and hollow forms are not). Coefficients can be fitted after the fact by linear least squares. Must compare at **equal total parameter count**. Prior art: Terzopoulos & Metaxas deformable superquadrics (1991), SPHARM. |
| LLM picks the primitive type for each part | Deprioritized | Strong cheap baseline: fit every type to each part and choose by BIC/MDL. The LLM must beat that. |
| Signed residual fitting (subtractive primitives) | Viable alternative | ResFit is union-only. Related work: Wu et al. 2018 (MDL-based CSG from point clouds), InverseCSG (2018), CSG-Stump, CAPRI-Net, D²CSG (SFU), DiffCSG, negative primitives in convex decomposition (2024). |
| ASIA segmentation (instructors' paper, SIGGRAPH Asia 2025) | Dropped from the core pipeline | Code not released (repo README says "coming soon"). Needs about 25–30 annotated images and 3–4 A100-hours of training per category, which doesn't fit unseen shapes of unknown category. Cite as related or future work, and ask the TA about code. |
| PartAgent (Nov 2026) | Not reimplementing | Code not released. Depends on paid models (GPT-Image-2.5 and a GPT reasoning model). Ablation: P3-SAM alone 58.51 partition mIoU, expert integration only 65.11, full method 65.98, so the agent loop adds little. Optimizes semantic parts, not primitive-friendly ones. |
| SAMPart3D | Backup option | Works without its LLM labelling step. About 6 minutes per shape (about 1 min SAM masks, about 5 min MLP training). Needs Blender 4.0 and the PTv3-object checkpoint. |
| P3-SAM (Tencent Hunyuan3D-Part) | Backup option | Code released, feedforward, takes point clouds with normals. |
| **PartField (NVIDIA, ICCV 2025)** | **Chosen segmenter** | Feedforward: under 1 s per shape plus a few seconds of clustering. Produces a hierarchical part tree. Its triplane feature field can be queried at any 3D point, including inside the shape. SuperFit already depends on it. |

### Evaluation principles (apply to every experiment)

- Plot accuracy (IoU at 128³, Chamfer distance) against **total parameter count**, not just primitive count.
- Also report SuperFit's semantic metrics (`--include_semantic`).
- **Baselines:** ResFit with a single primitive type (e.g., `--ablation 2` superquadric, or SuperFrustum), run on the whole shape with no segmentation.

---

## 4. Direction: segmentation-informed fitting with PartField

There are two ways to answer the "segment first" critique. Both need the same segmentation outputs, which is the immediate task.

1. **Soft guidance (easiest).** Feed PartField leaf labels into SuperFit's existing `SEMANTIC_LOSS` hook in place of PartObjaverse ground-truth labels. Baseline: plain ResFit. Question: does automatic segmentation guidance help without any human annotation?
2. **Fitting-aware segmentation.** Fit primitives to parts and use fitting error to decide where to cut PartField's hierarchical tree. Merge two parts if one primitive fits their union well, and split a part if it fits poorly. This answers "decompositions ignore what primitives can represent."

**Fitting-loss detail for per-part fitting:** do not penalize a part's primitives for extending into neighbouring parts' interiors. Only the part's outer surface and the space outside the shape constrain it, since the union only has to match the outer surface. This is why the segmentation output marks **cut faces** (see §5).

---

## 5. Task: end-to-end segmentation pipeline

### Goal

**Input:** a mesh (`.obj`, required), and optionally the shape's SDF (`.npz`). The pipeline samples its own points.

**Output:** SDFs of the segmented parts, organized as PartField's hierarchical part tree.

### 5.1 Facts about PartField's code (verified)

- **Repo and license:** https://github.com/nv-tlabs/PartField. NVIDIA License, **non-commercial research and educational use only** (fine for a course).
- **Checkpoint:** `model_objaverse.ckpt` from Hugging Face (`mikaelaangel/partfield-ckpt`). The PartNet-trained model is not released for licensing reasons.
- **Environment:** Python 3.10, PyTorch 2.4, CUDA 12.4. This differs from SuperFit's 2.9.1/12.8. **Recommendation:** run segmentation in its own conda environment as a separate stage and pass results through files.
- **Normalization (`partfield/dataloader.py`):** mesh vertices are moved to the bounding-box center and scaled by `2*0.9 / max_extent`, so the shape lies within about ±0.9. All triplane queries must use this frame.
- **Inference (`partfield/model_trainer_pvcnn_only_demo.py::predict_step`):**
  - `planes = triplane_transformer(pvcnn(pc))`, then split into `sdf_planes` (64 channels) and `part_planes` (448 channels).
  - In mesh mode, per-face features are the mean over `n_point_per_face` random samples on each face. They are saved as `part_feat_{uid}_0_batch.npy`.
  - **The triplane itself is not saved.**
- **Querying:** `partfield/model/PVCNN/encoder_pc.py::sample_triplane_feat(part_planes, normalized_pos)` takes coordinates in [-1, 1].
- **Clustering (`run_part_clustering.py::solve_clustering`):**
  - Runs `AgglomerativeClustering(connectivity=face_adjacency, n_clusters=1)` on per-face features.
  - Saves **flat** face labels for each K from `max_num_clusters` down to 1 (`cluster_out/{uid}_0_{K:02d}.npy`) plus colored `.ply` files.
  - **The merge tree (`clustering.children_`) is not saved.**
  - Label values are union-find roots, not 0..K-1. A relabel is computed but never used.
  - Adjacency options: `--option 0` (naive face adjacency, components chained) and `--option 1 --with_knn True` (KNN + MST pseudo-edges, better for meshes with many components).
- **Mesh cleanup changes face indices.** `preprocess_mesh True` merges duplicate vertices and faces, and the remesh path rebuilds the mesh. In both cases face labels refer to the **processed** mesh, so the pipeline must save that mesh.
- **Interior features:** the paper says the field extends smoothly inside the shape, but its interior supervision came from PartNet tetrahedral meshes, and that model is not public. Interior features from the public checkpoint are probably unsupervised, so treat them as untrusted until tested.
- **Template:** SuperFit's `superfit/optim/semantic_loss.py::CustomModel.custom_predict` already wraps PartField for arbitrary points.

### 5.2 PartField modification plan

1. **Split encoding from querying.** Add `encode(points_or_mesh) -> (part_planes, center, scale)` and `query(part_planes, xyz_world, center, scale) -> features`. Base them on `predict_step` and `CustomModel.custom_predict`. Save `part_planes` (fp16 `.pt`) together with `center` and `scale`.
2. **Save the full merge tree.**
   - In the clustering step, keep `clustering.children_`, and set `compute_distances=True` so merge heights are available.
   - Truncate the tree at `K_max` leaves (default 20; configurable): the first K_max-cluster state becomes the leaves, and the merges above it become internal nodes. That gives `2*K_max - 1` nodes.
   - Relabel leaves to 0..K_max-1.
3. **Keep face indexing consistent.** Always save the mesh that the labels refer to (after any preprocessing), or map labels back to the original faces by nearest face centroid.
4. **Add the volume stage** (§5.3) as a new script rather than editing PartField's files further.

### 5.3 Pipeline stages

**Stage 0: inspect inputs (do this first)**

- Load one example `.npz` and record its keys, dtype, resolution and grid bounds.
- Check alignment with the `.obj` by trilinearly sampling the SDF at mesh vertices; values should be about 0. Also check the sign convention (expected: negative inside).
- Count points in the `.ply`. It is probably a few thousand, much sparser than PartField's usual 100k surface samples, so prefer mesh mode on the `.obj`.
- If no SDF is supplied, compute one from the mesh (e.g., `mesh2sdf`, already a PartField dependency). For non-watertight meshes, use the generalized winding number for inside/outside (libigl `fast_winding_number`).

**Stage 1: features (PartField environment, GPU)**

- Run mesh-mode inference on the `.obj` (try `preprocess_mesh` on messy meshes).
- Save per-face features, `part_planes`, `center`, `scale`, and the mesh actually used.

**Stage 2: surface segmentation and tree**

- Run agglomerative clustering on the faces (both adjacency options available as flags).
- Save the truncated tree and leaf face labels.

**Stage 3: interior labelling on the SDF grid (CPU)**

Inside voxels are those with SDF ≤ 0. Implement two methods behind a flag and compare them:

- **(a) Geodesic propagation (default).**
  - Seed: inside voxels within about 1 voxel of the surface take the label of the nearest face (closest-point query in the grid's world frame).
  - Propagate: a multi-source shortest-path or BFS that moves only through inside voxels (26-connectivity), so labels never jump across gaps between nearby parts (e.g., a handle and the body).
- **(b) Feature-based.**
  - Query `part_planes` at inside voxel centers, after mapping them into PartField's normalized frame.
  - Compute each leaf's mean feature from its faces.
  - Assign each voxel to the leaf with the highest cosine similarity.
  - Optionally blend with (a).
- **Clean-up:**
  - Within each leaf, keep the connected component(s) touching that leaf's surface faces, and reassign orphaned voxels to the label of their neighbours.
  - Optional later: multi-label graph-cut smoothing for flatter cuts between parts.

**Stage 4: part SDFs for every tree node**

- A node's region is the union of its leaves' labels.
- **Simple version:** occupancy → signed Euclidean distance transform × voxel size. Error is about half a voxel.
- **Preferred version (keeps the source surface accurate below voxel size):**
  1. Extend the leaf labels to all grid voxels, outside ones included, with a nearest-label transform (`scipy.ndimage.distance_transform_edt(..., return_indices=True)`).
  2. For each node, compute the signed distance to the boundary of its label region, `sdf_region`.
  3. Set `sdf_part = max(sdf_source, sdf_region)`. This is the intersection of the shape with the region: an approximate SDF that is exact along the original outer surface.
- **Cut mask:** mark voxels near the part's zero level set where `sdf_region >= sdf_source`. These lie on cut faces, not the original surface, and the fitting loss should ignore them.
- **Optional:** run marching cubes on each node's SDF to get watertight part meshes, both for visualization and as ResFit input (`mesh_to_assembly.py` expects watertight meshes).

### 5.4 Output layout (per shape)

```
out/<shape_id>/
  mesh_used.ply            # mesh the face labels refer to
  frame.json               # PartField center/scale; SDF grid origin, voxel size, resolution
  partfield/part_planes.pt # triplane (fp16)
  partfield/face_feat.npy  # per-face features
  tree.json                # nodes: id, parent, children, leaf_ids, merge_height,
                           #        n_faces, n_inside_voxels, volume, bbox
  leaf_face_labels.npy     # per-face leaf label (0..K_max-1)
  leaf_voxel_labels.npz    # label per inside voxel (-1 outside), per interior method
  parts/node_<id>.npz      # sdf (same grid/frame as input), occupancy, cut_mask
  parts/node_<id>.obj      # optional marching-cubes mesh
  vis/                     # colored meshes per K, label-volume slice PNGs
```

### 5.5 Validation checklist (run on all 5 example shapes)

- [ ] The union of leaf occupancies equals the source occupancy exactly. No inside voxel is unlabelled, and no voxel has two labels.
- [ ] Each leaf's voxel region is connected, or every component touches that leaf's surface faces.
- [ ] For each internal node, its occupancy equals the union of its children's.
- [ ] Each part SDF's zero level set matches the source surface wherever `cut_mask` is false. Check with mean absolute SDF error at source surface samples.
- [ ] Interior methods (a) and (b): report agreement as % of voxels, and inspect slices where they disagree.
- [ ] Runtime per shape, split by stage (target: well under a few minutes).
- [ ] Visual check: colored segmented meshes at K = 4, 8, 12, 20 for each shape.

### 5.6 Open questions to resolve early

- `.npz` format, resolution and coordinate frame (Stage 0).
- Whether `preprocess_mesh` or the KNN adjacency option is needed for the professor's meshes.
- A good default K_max for these shapes (start at 20; check which tree levels look primitive-friendly).
- GPU availability where the pipeline will run (PartField needs CUDA).

---

## 6. After segmentation: planned experiments

1. **Per-part ResFit with cut-face don't-care masks.** Use one primitive type everywhere, then a choice of type per part. Compare with whole-shape ResFit at equal parameter count.
2. **Soft guidance.** Run `SEMANTIC_LOSS=True` with PartField leaf labels at several K. Compare with plain ResFit.
3. **Fitting-aware tree cut.** Choose tree nodes by fitting error plus parameter cost (BIC/MDL-style).

---

## 7. References

- SuperFrusta / ResFit: https://arxiv.org/abs/2512.09201 — code https://github.com/BardOfCodes/superfit
- PartField: https://arxiv.org/abs/2504.11451 — code https://github.com/nv-tlabs/PartField
- SAMPart3D: https://arxiv.org/abs/2411.07184 — code https://github.com/Pointcept/SAMPart3D
- P3-SAM: https://arxiv.org/abs/2509.06784 — code https://github.com/Tencent-Hunyuan/Hunyuan3D-Part
- PartAgent: https://arxiv.org/abs/2611.32554
- ASIA: https://arxiv.org/abs/2509.24288 — https://sairajk.github.io/asia
- HoloPart (amodal part completion): https://arxiv.org/abs/2504.07943
- EMS superquadric recovery: https://arxiv.org/abs/2111.14517
- Marching-Primitives: https://arxiv.org/abs/2303.13190
- D²CSG: https://arxiv.org/abs/2301.11497
- SweepNet: https://arxiv.org/abs/2407.06305
- Generalized winding numbers: Jacobson et al., SIGGRAPH 2013. Fast winding numbers: Barill et al., SIGGRAPH 2018.
- fTetWild: https://arxiv.org/abs/1908.03581