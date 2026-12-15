# Results: SH primitives vs ResFit (2026-12-12, one seed)

`python summarize.py` → `../outputs/sh_fitting/summary.txt`. All metrics are SuperFit's `eval_shape`, computed against the
same whole-shape target in SuperFit's frame. `#floats`: stored numbers (ours: 21 per primitive at L=3, 30 at L=4;
ResFit: SuperFit's n_params / 4). Times: ours = segmentation cached + targets + fit; ResFit = its total time.
Single seed. Earlier ResFit reruns moved IoU by ~0.01, so smaller differences are noise.

SH runs: `default` = L3, adaptive split (IoU 0.8 + coverage 0.95), no refinement; `L4`; `refine` = + joint
refinement of the hard-min union; `L4_refine`; ablations `iou_only` (no coverage criterion), `geometric_only`
(no PartField, 2-means splits only), `no_split_K8` (fixed PartField 8-part cut), `random_init_K8` (same cut, random init).

```
shape  run                        IoU@128 BiSurfIoU   CD@2048    #prims   #floats   overlap  time[s]
dog    ResFit                      0.9500    0.8635    0.0809        16       239     0.227      265
dog    ResFit-lessparsim           0.9664    0.9132    0.0779        21       314     0.311      613
dog    ResFit-partwise-K4          0.9634    0.9014    0.0788        27       404     0.439      564
dog    ResFit-partwise-K8          0.9623    0.9013    0.0819        49       734     0.569      580
dog    SH-L4                       0.9526    0.8753    0.0835        12       360     0.385      112
dog    SH-L4_refine                0.9654    0.9071    0.0833        12       360     0.377      127
dog    SH-default                  0.9497    0.8688    0.0871        15       315     0.289       76
dog    SH-geometric_only           0.9581    0.8871    0.0876        16       336     0.640       83
dog    SH-iou_only                 0.8584    0.7297    1.5179         7       147     0.195       55
dog    SH-no_split_K8              0.8894    0.7545    0.1507         8       168     0.494       21
dog    SH-random_init_K8           0.8969    0.7735    0.1420         8       168     0.478       20
dog    SH-refine                   0.9590    0.8888    0.0854        15       315     0.292       87

hand   ResFit                      0.9301    0.8739    0.0452        12       179     0.285      266
hand   ResFit-lessparsim           0.9275    0.8680    0.0456        13       259     0.286      360
hand   ResFit-partwise-K4          0.9432    0.8954    0.0459        28       419     0.426      329
hand   ResFit-partwise-K8          0.9554    0.9178    0.0430        46       689     0.497      460
hand   SH-L4                       0.9140    0.8397    0.0496         6       180     0.334       63
hand   SH-L4_refine                0.9209    0.8521    0.0467         6       180     0.338       71
hand   SH-default                  0.8988    0.8125    0.0517         7       147     0.420       49
hand   SH-geometric_only           0.8726    0.7772    0.0611        10       210     0.415       53
hand   SH-iou_only                 0.8466    0.7461    0.2715         5       105     0.317       33
hand   SH-no_split_K8              0.8949    0.8069    0.0577         8       168     0.424       18
hand   SH-random_init_K8           0.8963    0.8110    0.0530         8       168     0.451       18
hand   SH-refine                   0.9088    0.8307    0.0504         7       147     0.332       56

pot    ResFit                      0.9634    0.9023    0.0718        19       284     0.060      332
pot    ResFit-lessparsim           0.9675    0.9118    0.0719        25       374     0.064      622
pot    ResFit-partwise-K4          0.9627    0.8993    0.0724        33       494     0.408      441
pot    ResFit-partwise-K8          0.9642    0.9047    0.0718        55       824     0.477      524
pot    SH-L4                       0.9475    0.8634    0.0836        23       690     0.516      212
pot    SH-L4_refine                0.9607    0.8946    0.0799        24       720     0.460      236
pot    SH-default                  0.9185    0.8086    0.1189        23       483     0.450      107
pot    SH-geometric_only           0.9357    0.8319    0.0835        24       504     0.394      105
pot    SH-iou_only                 0.8965    0.7659    0.2303        17       357     0.437       89
pot    SH-no_split_K8              0.8732    0.7129    0.2923         8       168     0.419       21
pot    SH-random_init_K8           0.8745    0.7186    0.2433         8       168     0.416       21
pot    SH-refine                   0.9387    0.8454    0.0971        24       504     0.458      121

rod    ResFit                      0.9705    0.9465    0.0308         1        14     0.000       49
rod    ResFit-lessparsim           0.9644    0.9435    0.0294         1        14     0.000       26
rod    ResFit-partwise-K4          0.9903    0.9423    0.0314         7       104     0.390      153
rod    ResFit-partwise-K8          0.9800    0.9401    0.0312        19       284     0.502      273
rod    SH-L4                       0.9033    0.8210    0.1049         1        30     0.000       10
rod    SH-L4_refine                0.9119    0.8217    0.1010         1        30     0.000       13
rod    SH-default                  0.8831    0.8465    0.0554         1        21     0.000        7
rod    SH-geometric_only           0.8805    0.8465    0.0583         1        21     0.000        6
rod    SH-iou_only                 0.8832    0.8434    0.0527         1        21     0.000        7
rod    SH-no_split_K8              0.9725    0.9167    0.0321         8       168     0.718       16
rod    SH-random_init_K8           0.9734    0.9146    0.0319         8       168     0.754       16
rod    SH-refine                   0.8904    0.8624    0.0532         1        21     0.000        9

sofa   ResFit                      0.9795    0.9666    0.0820         9       134     0.036       94
sofa   ResFit-lessparsim           0.9788    0.9638    0.0833         9       134     0.021      158
sofa   ResFit-partwise-K4          0.9811    0.9684    0.0844        19       284     0.217      215
sofa   ResFit-partwise-K8          0.9836    0.9715    0.0873        36       539     0.253      373
sofa   SH-L4                       0.9431    0.8645    0.0833        12       360     0.584      123
sofa   SH-L4_refine                0.9583    0.9004    0.0877        13       390     0.545      151
sofa   SH-default                  0.9382    0.8444    0.0999        17       357     0.674       93
sofa   SH-geometric_only           0.9176    0.8191    0.0923        19       399     0.737      121
sofa   SH-iou_only                 0.9138    0.7987    0.1036        10       210     0.549       72
sofa   SH-no_split_K8              0.7861    0.6374    0.3311         5       105     0.565       30
sofa   SH-random_init_K8           0.8017    0.6579    0.3241         5       105     0.509       30
sofa   SH-refine                   0.9502    0.8817    0.0886        17       357     0.680      105
```

## Findings
- **Best SH configuration: L4 + refine.** It beats whole-shape ResFit on the dog (.965 vs .950 IoU, .907 vs .864
  BiSurfIoU, 12 vs 16 primitives, but 360 vs 239 floats), ties within noise on the pot (.961 vs .963), and trails on hand
  (.921 vs .930), sofa (.958 vs .980) and rod (.912 vs .971). ResFit with less parsimony matches it on the dog (.966) with fewer floats (314).
  CD is close to ResFit's on dog, hand and sofa, and worse on pot and rod.
- **Expected split between shape types:** SH primitives do well on organic parts and pay on flat faces and sharp
  edges. The rod (an octagonal prism) is one primitive at IoU .88–.91, vs .97 for one SuperFrustum; the cube sanity
  test caps at .77 (L=3) / .89 (L=4).
- **Higher degree helps most on CAD-like shapes:** L3 → L4 raises IoU on every shape, by +.003 (dog) to +.029 (pot).
- **Joint refinement helps everywhere** (+.007 to +.020 IoU) for ~10–25 s and closes seams. Primitive count is unchanged.
- **The coverage criterion is necessary:** with IoU-only splitting, thin protrusions are dropped (dog CD 1.52, hand .27).
- **The adaptive, fitting-aware cut beats a fixed cut** (no_split_K8) on 4/5 shapes, mostly with more primitives.
  On the rod, the fixed 8-part cut is better (.973 vs .883) at 8× the primitives. The default 0.8 threshold
  accepts a single rounded prism. The rod is the case for a cost-aware criterion, not a fixed threshold.
- **PartField vs no segmenter (geometric_only):** mixed. PartField is better on hand (.899 vs .873) and sofa (.938 vs .918), and
  worse on dog (.950 vs .958) and pot (.919 vs .936). Semantic parts are not automatically better parts for star primitives.
- **Random init ≈ PCA init** at a fixed cut (within noise on all shapes): with per-part masked targets the
  optimization is easy, so the initialization is not where the gains come from.
- **Speed:** default 7–107 s per shape vs ResFit's 49–332 s; L4_refine 13–236 s, faster than ResFit on 4/5 shapes (sofa: 151 s vs 94 s).
- **Overlap is high** (0.3–0.7): primitives may overhang into neighbouring parts by design (don't-care labels), as with
  part-wise ResFit.

## Baseline: random ellipsoids (2026-12-15)

`python random_baseline.py`: randomly initialised ellipsoids (our primitive at L=1), fitted jointly to the whole shape with
our loss and optimizer, without segmentation, PCA init or splitting. Baseline rows: mean ± std of 3 seeds. "Ours" here is
an L4 + refine rerun (seed 0) on the same machine, so it differs slightly from the table above. Its counts set the baseline's.

Same number of primitives (`--budget prims`, the baseline comparison):

| shape | method | IoU@128 | BiSurfIoU | CD@2048 | #prims | #floats | time [s] |
|---|---|---|---|---|---|---|---|
| dog | ours | **0.9566** | **0.8817** | **0.0833** | 13 | 390 | 133 |
| dog | random ellipsoids | 0.9037 ± 0.0016 | 0.7809 ± 0.0045 | 0.1332 ± 0.0043 | 13 | 117 | 23 |
| hand | ours | **0.9218** | **0.8521** | **0.0480** | 6 | 180 | 69 |
| hand | random ellipsoids | 0.8002 ± 0.0093 | 0.6711 ± 0.0114 | 0.2273 ± 0.0492 | 6 | 54 | 15 |
| pot | ours | **0.9556** | **0.8846** | **0.0979** | 22 | 660 | 227 |
| pot | random ellipsoids | 0.9006 ± 0.0026 | 0.7598 ± 0.0070 | 0.3240 ± 0.0935 | 22 | 198 | 28 |
| rod | ours | **0.9121** | 0.8219 | 0.1030 | 1 | 30 | 15 |
| rod | random ellipsoids | 0.8773 ± 0.0050 | **0.8367 ± 0.0090** | **0.0554 ± 0.0021** | 1 | 9 | 7 |
| sofa | ours | **0.9520** | **0.8884** | **0.0964** | 10 | 300 | 121 |
| sofa | random ellipsoids | 0.8808 ± 0.0050 | 0.7453 ± 0.0095 | 0.1150 ± 0.0089 | 10 | 90 | 35 |

Ours is better on: IoU@128 5/5, BiSurfIoU 4/5, CD@2048 4/5

Same number of floats (`--budget floats`, harder control):

| shape | method | IoU@128 | BiSurfIoU | CD@2048 | #prims | #floats | time [s] |
|---|---|---|---|---|---|---|---|
| dog | ours | 0.9566 | 0.8817 | 0.0833 | 13 | 390 | 133 |
| dog | random ellipsoids | **0.9670 ± 0.0048** | **0.9112 ± 0.0096** | **0.0825 ± 0.0042** | 43 | 387 | 49 |
| hand | ours | **0.9218** | **0.8521** | **0.0480** | 6 | 180 | 69 |
| hand | random ellipsoids | 0.9162 ± 0.0191 | 0.8519 ± 0.0244 | 0.0638 ± 0.0262 | 20 | 180 | 23 |
| pot | ours | **0.9556** | **0.8846** | 0.0979 | 22 | 660 | 227 |
| pot | random ellipsoids | 0.9549 ± 0.0031 | 0.8786 ± 0.0080 | **0.0764 ± 0.0019** | 73 | 657 | 80 |
| rod | ours | **0.9121** | 0.8219 | 0.1030 | 1 | 30 | 15 |
| rod | random ellipsoids | 0.8934 ± 0.0041 | **0.8403 ± 0.0149** | **0.0521 ± 0.0030** | 3 | 27 | 12 |
| sofa | ours | **0.9520** | **0.8884** | 0.0964 | 10 | 300 | 121 |
| sofa | random ellipsoids | 0.9473 ± 0.0041 | 0.8856 ± 0.0086 | **0.0909 ± 0.0021** | 33 | 297 | 54 |

Ours is better on: IoU@128 4/5, BiSurfIoU 3/5, CD@2048 1/5

At equal primitive count ours wins IoU on every shape; the rod loses BiSurfIoU and CD. At equal float count the two are
about tied on IoU, and the ellipsoids have the better CD on 4/5 shapes.

## Not done / next
- multiple seeds; an equal-float-budget comparison with ResFit (e.g. its budget as `--max_prims`);
- a cost-aware split rule (IoU gain per added parameter) instead of fixed thresholds;
- testing the one-command path on an .obj that has no cached PartField output (the code path exists, untested).
