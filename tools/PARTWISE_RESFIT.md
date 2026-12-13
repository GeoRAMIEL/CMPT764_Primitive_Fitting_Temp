# Part-wise ResFit with cut-face don't-care masks

Handoff §6, experiment 1: fit SuperFit's ResFit separately to each part of a cut of PartField's tree
(K parts), take the union of the part assemblies, and compare with whole-shape ResFit.

## Files (all ours unless noted)

| file | what |
|---|---|
| `tools/partwise_resfit.py` | driver: builds part targets, runs ResFit per part, evaluates the union |
| `tools/run_partwise_all.sh` | batch over shapes × K ∈ {4, 8} × mode ∈ {dontcare, plain} |
| `tools/summarize_partwise.py` | table vs whole-shape ResFit (`outputs/superfit_default`) |
| `superfit/superfit/algos/care_mask.py` | new hook: optional don't-care predicate, off by default |
| `superfit/superfit/optim/fast_opt.py` | SuperFit (MIT), **modified**: lines marked `[partwise-dontcare]` |
| `superfit/superfit/algos/eval_tools.py` | SuperFit (MIT), **modified**: lines marked `[partwise-dontcare]` |

With no care function set, SuperFit behaves exactly as before (each edit is guarded by `is not None`).

## Method

**Frame.** Everything is fitted in SuperFit's frame of the *whole* shape (`v_sf = s·(v_obj + t)`,
bbox centred, longest side in [-0.9, 0.9]). All parts share it, so the union needs no transform and
the part runs use the same 256³ / 128³ / 64³ grids as the whole-shape baseline.

**Part target.** `P = max(T, R)` on SuperFit's 256³ grid, re-distanced with SuperFit's own
`renorm_target_sdf` and meshed with its FlexiCubes `sdf_to_mesh` (watertight; ResFit needs a mesh).
`T` = SuperFit's whole-shape target SDF (exactly what the baseline fits); `R` = the region SDF of the
tree node, built from our PartField labels (`leaf_voxel_labels.npz["final"]`, 128³ npz-frame grid,
same `region_sdf` as the part SDFs) and resampled trilinearly. So a part target's outer surface is the
shape's surface and its cut faces come from the PartField segmentation.

**Don't-care region** (`--mode dontcare`), with a margin τ = 1 PartField voxel:

    occupancy samples:     dontcare(p) = T(p) < -τ  and  R(p) > 0    (inside the shape, beyond the cut)
    target-surface samples: dontcare(p) = T(p) < -τ                  (on a cut face, not on the shape's surface)

So a part must fill its own volume right up to the cut, but may overhang into its neighbours.
(A first version used `R(p) > -τ` for occupancy too. That left a τ-thick layer at every cut that
neither neighbour had to fill: hollow pockets in the union, 18% of the fitted surface on the sofa with
K = 8. Those runs are kept as `*_dontcare_v1gap`.) Every place ResFit
compares the prediction with the target drops these points:
- the occupancy loss on the grid nodes (`fast_opt`, grid nodes removed from the dilated target set);
- the surface-SDF loss (surface samples on cut faces removed);
- the surface-adjacent occupancy loss (mask multiplied by care, re-evaluated every time the samples
  are renewed, including the samples SuperFit draws on the predicted surface);
- the IoU used for early stopping and best-iterate selection inside the optimizer;
- the reconstruction measure (`surface_iou_wt_curvature`) used by pruning, round acceptance and
  ResFit's stopping rule (`eval_tools`, both the single and batched versions).

MSD decomposition needs no change: it only seeds primitives inside the part's uncovered volume.
A part's primitives may therefore overhang into its neighbours' interiors for free, but are still
penalized for leaving the shape. `--mode plain` uses the same part targets without the mask, so cut
faces act as real surface (ablation).

**Evaluation.** The singular program of each part is the better (by ResFit's objective, under the same
masked measure) of SuperFit's `sampling_based_pruning` result and the deterministic program (existence
logits thresholded). The deterministic fallback was added after sampling dropped a needed primitive on
one dog part (measure 0.91 → 0.43; run kept as `dog_K8_dontcare_v2samplingdrop`); only `dog_K8_dontcare`
was rerun with it, the other runs used sampling only. the union is `SmoothUnion(·, ·, k=0)`
(a hard min) of the part programs, evaluated by SuperFit's `eval_shape` against the whole-shape
target, i.e. exactly the metrics the whole-shape baseline reports.

## Run

    cd superfit && source ../.venv/bin/activate
    python ../tools/partwise_resfit.py --shape dog --K 8 --mode dontcare   # one run
    ../tools/run_partwise_all.sh                                          # everything (from root: tools/run_partwise_all.sh)
    cd .. && python tools/summarize_partwise.py
    python tools/render_compare.py reference_models_processed/dog/dog.obj outputs/partwise_resfit/dog_K8_dontcare out.png

Outputs per run (`outputs/partwise_resfit/<shape>_K<K>_<mode>/`): `summary.json` (per-part prims,
measure, time; union metrics; frame), `parts/target_node_XX.obj`, `parts/fit_node_XX.obj`,
`parts/program_node_XX.pkl`, `union_program.pkl`, `full_mesh.obj`, `primitive_*.obj`
(`summary.json["primitive_part"]` gives each primitive's node), `run.log`.

## Results (2026-12-12, one seed, VarAxisSF everywhere, SuperFit default config)

`python tools/summarize_partwise.py` (all runs incl. superseded ones: `outputs/partwise_resfit/summary.txt`).
`whole` = whole-shape ResFit, `outputs/superfit_default`; `whole-lessparsim` = whole-shape ResFit with
`experiments/configs/less_parsimony.json` (MPS_LEN_WEIGHT −1e-4, LOSS_PRIMITIVE_COUNT_ALPHA 5e-4, EARLY_STOP_ITER 3,
finer MSD), `outputs/superfit_less_parsimony`, via `tools/run_superfit.py`. Metrics: SuperFit's `eval_shape` against the
same whole-shape target. Renders: `outputs/partwise_resfit/<run>/compare.png` (reference / primitives / union).

```
shape  run                  IoU@128 BiSurfIoU   CD@2048    #prims   #params   overlap  time[s]  prims/part
dog    whole                 0.9500    0.8635    0.0809        16       956     0.227      265  
dog    whole-lessparsim      0.9664    0.9132    0.0779        21      1256     0.311      613  
dog    K4 dontcare           0.9634    0.9014    0.0788        27      1616     0.439      564  5 7 9 6
dog    K4 plain              0.9566    0.8874    0.0915        38      2276     0.302      521  6 7 13 12
dog    K8 dontcare           0.9623    0.9013    0.0819        49      2936     0.569      580  6 5 6 5 4 10 7 6
dog    K8 plain              0.9564    0.8909    0.1199        70      4196     0.360      903  7 6 6 6 11 12 8 14

hand   whole                 0.9301    0.8739    0.0452        12       716     0.285      266  
hand   whole-lessparsim      0.9275    0.8680    0.0456        13      1036     0.286      360  
hand   K4 dontcare           0.9432    0.8954    0.0459        28      1676     0.426      329  5 7 8 8
hand   K4 plain              0.9321    0.8806    0.0497        35      2096     0.278      404  5 10 10 10
hand   K8 dontcare           0.9554    0.9178    0.0430        46      2756     0.497      460  5 4 5 6 6 6 6 8
hand   K8 plain              0.9369    0.8915    0.0640        56      3356     0.305      718  6 6 5 6 7 6 11 9

pot    whole                 0.9634    0.9023    0.0718        19      1136     0.060      332  
pot    whole-lessparsim      0.9675    0.9118    0.0719        25      1496     0.064      622  
pot    K4 dontcare           0.9627    0.8993    0.0724        33      1976     0.408      441  6 6 7 14
pot    K4 plain              0.9539    0.8836    0.1215        45      2696     0.122      804  7 9 10 19
pot    K8 dontcare           0.9642    0.9047    0.0718        55      3296     0.477      524  8 5 6 6 5 6 12 7
pot    K8 plain              0.9557    0.8862    0.1421        68      4076     0.219      979  7 6 6 9 7 6 17 10

rod    whole                 0.9705    0.9465    0.0308         1        56     0.000       49  
rod    whole-lessparsim      0.9644    0.9435    0.0294         1        56     0.000       26  
rod    K4 dontcare           0.9903    0.9423    0.0314         7       416     0.390      153  1 1 2 3
rod    K4 plain              0.9788    0.9284    0.0453        20      1196     0.096      229  1 7 7 5
rod    K8 dontcare           0.9800    0.9401    0.0312        19      1136     0.502      273  3 4 3 2 1 2 3 1
rod    K8 plain              0.9658    0.9087    0.0987        43      2576     0.150      401  5 4 5 6 5 4 7 7

sofa   whole                 0.9795    0.9666    0.0820         9       536     0.036       94  
sofa   whole-lessparsim      0.9788    0.9638    0.0833         9       536     0.021      158  
sofa   K4 dontcare           0.9811    0.9684    0.0844        19      1136     0.217      215  1 5 6 7
sofa   K4 plain              0.9698    0.9403    0.1343        19      1136     0.129      252  2 4 6 7
sofa   K8 dontcare           0.9836    0.9715    0.0873        36      2156     0.253      373  3 7 2 2 9 6 3 4
sofa   K8 plain              0.9633    0.9379    0.1180        33      1976     0.105      442  5 6 2 2 6 6 2 4
```

Findings:
- **Don't-care beats plain in every pair (10/10)**, on IoU, BiSurfIoU and CD, mostly with fewer
  primitives (8/10 fewer, sofa equal/+3). Plain fits must stop exactly at cut faces, so parts get
  over-segmented (rod K8: 43 vs 19 primitives) and the union has gaps along the cuts (3–15% of its
  surface lies > 0.03 inside the shape, vs ≤ 1.6% with don't-care), which shows up in CD.
- **vs whole-shape ResFit:** don't-care part-wise fitting raises IoU / BiSurfIoU on dog, hand, rod and sofa
  (largest: hand K8 .930 → .955 / .874 → .918) and ties on pot, but with **2–4× the primitives**. This is
  NOT a comparison at equal parameter count. CD barely moves (pot, sofa slightly worse).
- **Weaker-parsimony control (`whole-lessparsim`) does not reach equal primitive count**: it adds 0–6
  primitives (dog 16→21, pot 19→25, hand 12→13, rod 1→1, sofa 9→9), so the reconstruction-vs-count
  trade-off is not what holds ResFit back on hand/rod/sofa. Where it does add primitives it matches or
  beats K4 don't-care with fewer of them (dog .966 @21 vs .963 @27; pot .968 @25 vs .963 @33), so the
  part-wise gain on dog/pot is explained by primitive budget alone. On hand (.928 vs .943/.955), rod
  (.964 vs .990 @7) and sofa (.979 vs .981/.984) part-wise fitting is still ahead, but at 2–4× the count;
  a fixed-budget control (forcing N primitives) would be needed to settle those.
- **Every part costs ≥ 1 primitive and nothing merges across parts**: the rod (1 primitive whole) needs
  7 / 19 at K = 4 / 8. The tree cut should be chosen by fitting cost (handoff §6 exp. 3).
- **Overlap** goes up (0.2–0.6): primitives overhang into neighbours by design.
- **Noise:** single seed. Re-running dog K8 changed IoU by ~0.01 (.971 v1gap, .962 now), so differences
  below ~0.01 are not meaningful.
- **Time:** 2–3× the whole-shape run (one ResFit per part, sequential; 150–600 s per shape).
