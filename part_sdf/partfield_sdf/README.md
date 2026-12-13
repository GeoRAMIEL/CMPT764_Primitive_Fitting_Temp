# partfield_sdf — PartField part tree → per-part SDFs

New code for the CMPT464 project, built on NVIDIA PartField (non-commercial research license).
PartField's own files are unchanged: PartField is an upstream git submodule
(`../PartField`), and this code lives outside it in `part_sdf/`. Code adapted from PartField is marked `[PartField]` in
docstrings (`encoder.py`, `tree.py`). Implements the plan in `../../docs/segmentation_experiment_handoff.md` §5.

```
cd part_sdf && source ../.venv/bin/activate
python run_part_sdf.py --shapes_root ../reference_models_processed --out ../outputs/partfield_sdf   # all shapes, ~35 s each
python run_part_sdf.py --obj new.obj [--npz new/voxel_and_sdf.npz] --out ../outputs/partfield_sdf  # unseen shape
python validate_part_sdf.py ../outputs/partfield_sdf                                                 # §5.5 checklist
python ../tools/render_partfield.py ../outputs/partfield_sdf/pot pot.png --K 4 8 12 20 --parts_K 8 20
```

Environment: the SuperFit venv (`../.venv`, torch 2.9.1+cu130, RTX 5070 Ti sm_120 — PartField's
torch 2.4/cu124 doesn't support this GPU). Added packages: torch-scatter (PyG wheel pt29cu130),
yacs, einops, scikit-learn, scikit-image, pytz, boto3, loguru, huggingface_hub.
Checkpoint: `PartField/model/model_objaverse.ckpt` (HF `mikaelaangel/partfield-ckpt`).
Lightning and the demo dataloader are not imported.

## Input facts (Stage 0, verified on all 5 shapes)
- `voxel_and_sdf.npz` is **not** a dense SDF: `voxels` (64³ bool), `sdf_points` (100k, in [-1,1]³),
  `sdf_values` (negative inside), `centroid`, `scale`.
- npz frame = `(v_obj - centroid) * scale`, centroid = vertex mean, scale = 1/max‖v−c‖ (unit sphere).
  Our exact SDF matches `sdf_values` to ~1e-3. **All outputs use this "world" frame.**
- `voxels[i,j,k]` is the node `(x=g[j], y=g[i], z=g[k])`, `g = linspace(-1,1,64)` (x/y swapped).
- `surface_points.ply`: 4096 points (too sparse for PartField; we sample 100k from the mesh).
- sofa.obj is a triangle soup: 267k faces, double-sided duplicates, inconsistent orientation
  (winding number ≈ 0 everywhere), and 23.7k faces buried inside the solid.

## Pipeline
| Stage | What | Where |
|---|---|---|
| 0 | merge vertices, drop degenerate/duplicate faces, split edges > 0.05 (rod: 48 → 23.8k faces, geometry unchanged); dense SDF on a 128³ node grid over [-1,1]³ (exact libigl distance; sign by winding number, or by flood fill + orientation-free probing when they disagree by > 1%, e.g. the sofa); drop internal faces | `geometry.py` |
| 1 | PartField `encode()` → `part_planes` (fp16, 1×3×448×128×128), `query()` at any world point; per-face mean features | `encoder.py` |
| 2 | face adjacency (vectorised version of PartField's facemst; `--adjacency mst|mst_knn|naive`), Ward agglomerative clustering, full merge tree truncated at K_max=20 (39 nodes) | `tree.py` |
| 3 | interior labels: seeds = inside nodes on the outer boundary layer → (a) geodesic multi-source Dijkstra inside the solid (default), (b) PartField feature cosine to leaf prototypes + component cleanup; then label smoothing (Gaussian vote, σ=1.5 vox) | `volume.py` |
| 4 | per node: nearest-label transform, region SDF (EDT, blurred 1 vox), `sdf_part = max(sdf_source, sdf_region)`, cut mask, label-based occupancy, marching-cubes mesh | `volume.py` |

## Output (`outputs/partfield_sdf/<shape>/`)
`mesh_used.ply` (world frame; labels refer to it) · `face_origin.npy` (mesh_used face → input .obj face) ·
`leaf_face_labels.npy` / `leaf_face_labels_original.npy` (on .obj faces) · `tree.json` (nodes: id, parent,
children, leaf_ids, merge_height, n_faces, area, n_inside_voxels, volume, bbox, n_cut_voxels; `cuts[K]` =
node ids of the K-part partition) · `frame.json` · `source_sdf.npz` · `leaf_voxel_labels.npz`
(geodesic, feature, feature_raw, final) · `partfield/part_planes.pt`, `face_feat.npy` ·
`parts/node_XX.npz`: `sdf` (fp16, 128³, world frame), `occupancy`, `cut_mask`, and when an npz was given
`sample_sdf`/`sample_cut` at the provided 100k `sdf_points` (exact on the source surface) ·
`parts/node_XX.obj` · `vis/` (segmentation_KXX.ply, interior_slices.png, render.png) · `summary.json`.

Node ids: leaves `0..K-1` (sorted by descending area), internal nodes `K..2K-2` in merge order, root `2K-2`.

Occupancy is label-based (an exact partition; internal = union of children). The SDF's zero set differs
from it only within ~1 voxel of cut faces (1–4% of inside voxels, all next to cuts), because the cut
SDF is blurred. Use `cut_mask` / `sample_cut` as "don't care" in fitting losses.

## Validation (`validation.json`, 2026-12-11, defaults)
| | dog | hand | pot | rod | sofa |
|---|---|---|---|---|---|
| unlabelled / multi-labelled inside voxels | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| internal node ≠ union of children (voxels) | 0 | 0 | 0 | 0 | 0 |
| floating leaf components | 0 | 0 | 0 | 0 | 0 |
| part SDF \|err\| at surface (voxels) / source grid's own | .016/.016 | .020/.020 | .017/.017 | .005/.005 | .030/.030 |
| source SDF sign agreement with npz samples, near surface | .997 | .998 | .997 | .999 | .982 |
| interior agreement geodesic vs feature | .83 | .80 | .79 | .58 | .51 |
| runtime (s; ~27 s is Stage 4 EDTs + compression) | 31 | 33 | 34 | 31 | 42 |

## Observations
- Segmentations are semantic: dog head/legs/ears/paws, hand fingers/thumb/palm/wrist, pot 4 handles +
  top loop + spout + body + base by K=8, sofa arms/legs/base/cushions.
- Rod (a plain octagonal prism): PartField splits it into lengthwise facet strips, so its parts are not
  primitive-friendly. This is a motivating case for the fitting-aware tree cut (merge when one primitive fits the union).
- Pot body at K≥12 breaks into arbitrary patches (no semantic boundary on a smooth body).
- Feature-based interior labels (b) are noisy deep inside (streaks in the sofa), consistent with the
  public checkpoint having no interior supervision. Geodesic (a) is the default.
- Sofa: with internal faces dropped, the cushions are no longer separated by the outer-surface features.
- Disk: ~1 GB for 5 shapes (fp16 SDFs for 39 nodes plus face features).
