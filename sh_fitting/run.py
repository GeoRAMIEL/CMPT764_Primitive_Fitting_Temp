"""One-command pipeline: mesh (.obj, optional instructor .npz) -> PartField part tree ->
adaptive per-part SH primitive fitting -> (optional) joint refinement -> SuperFit-style evaluation.

  python run.py --shape dog                                  # reference shape by name
  python run.py --obj new/new.obj [--npz new/voxel_and_sdf.npz] # unseen shape (PartField runs if needed)
  python run.py --shape dog --L 4 --refine --tag L4_refine

Outputs (outputs/sh_fitting/<name>_<tag>/): summary.json (metrics, nodes, per-part IoU, timing),
primitives.npz (center, rotation, scale, sh_coeffs per primitive, in SuperFit's frame; frame in summary.json),
full_mesh.obj (FlexiCubes mesh of the union, the one evaluated), primitive_XX.obj (explicit meshes),
run.log.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch as th

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from sh_prim.segment_adapter import load_shape, ensure_partfield, PartFieldTree, GeometricTree  # noqa: E402
from sh_prim.targets import ResFitSampling  # noqa: E402
from sh_prim.fit import fixed_degree_config, fit_parts, FitConfig  # noqa: E402
from sh_prim.init import init_from_parts, random_init  # noqa: E402
from sh_prim.split import adaptive_fit  # noqa: E402
from sh_prim.eval import eval_union, part_iou  # noqa: E402


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--shape", help="name under --shapes_root")
    p.add_argument("--shapes_root", default=os.path.join(ROOT, "reference_models_processed"))
    p.add_argument("--obj")
    p.add_argument("--npz", help="instructor voxel_and_sdf.npz (default: next to the .obj if present)")
    p.add_argument("--pf_root", default=os.path.join(ROOT, "outputs", "partfield_sdf"))
    p.add_argument("--out_root", default=os.path.join(ROOT, "outputs", "sh_fitting"))
    p.add_argument("--tag", default="default")
    p.add_argument("--L", type=int, default=3, help="max SH degree")
    p.add_argument("--iters", type=int, default=250, help="iterations per degree stage")
    p.add_argument("--fixed_K", type=int, default=None, help="no adaptive split: fit the K-part cut")
    p.add_argument("--start_K", type=int, default=1, help="adaptive split starts from this cut (1 = root)")
    p.add_argument("--threshold", type=float, default=0.8, help="split parts with part IoU below this")
    p.add_argument("--cov_threshold", type=float, default=0.95, help="split parts with coverage below this")
    p.add_argument("--cov_delta", type=float, default=0.05)
    p.add_argument("--max_prims", type=int, default=24)
    p.add_argument("--geometric_only", action="store_true", help="ablation: no PartField, 2-means splits only")
    p.add_argument("--no_collapse", action="store_true")
    p.add_argument("--init", choices=["pca", "random"], default="pca", help="random = ablation")
    p.add_argument("--refine", action="store_true", help="joint refinement of the union (Step E)")
    p.add_argument("--refine_iters", type=int, default=200)
    p.add_argument("--refine_lr", type=float, default=0.002)
    p.add_argument("--no_band_keep_positive", action="store_true", help="ResFit's exact band mask")
    p.add_argument("--lambda_smooth", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_prim_meshes", action="store_true")
    return p.parse_args()


class Tee:
    def __init__(self, path):
        self.f = open(path, "a")

    def __call__(self, *s):
        msg = " ".join(str(x) for x in s)
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()


def main():
    a = parse()
    if a.obj is None:
        a.obj = os.path.join(a.shapes_root, a.shape, f"{a.shape}.obj")
    name = os.path.splitext(os.path.basename(a.obj))[0]
    if a.npz is None:
        cand = os.path.join(os.path.dirname(a.obj), "voxel_and_sdf.npz")
        a.npz = cand if os.path.exists(cand) else None
    out = os.path.join(a.out_root, f"{name}_{a.tag}")
    os.makedirs(out, exist_ok=True)
    log = Tee(f"{out}/run.log")
    log(f"[run] {name}: {vars(a)}")
    th.manual_seed(a.seed)
    np.random.seed(a.seed)
    t_start = time.time()
    timing = {}

    t0 = time.time()
    pf_dir = None if a.geometric_only else ensure_partfield(a.obj, a.npz, a.pf_root, name)
    timing["segmentation_s"] = time.time() - t0  # ~0 when PartField outputs are cached
    t0 = time.time()
    shape = load_shape(a.obj, ResFitSampling())
    # main path: part tree from PartField; alternative: geometric tree (2-means splits) for ablation
    tree = GeometricTree(shape) if a.geometric_only else PartFieldTree(pf_dir, shape)
    timing["targets_s"] = time.time() - t0

    # build FitConfig (per-stage SH degree schedule, loss weights, etc.)
    cfg = fixed_degree_config(a.L, a.iters, band_keep_positive=not a.no_band_keep_positive,
                              lambda_smooth=a.lambda_smooth)
    t0 = time.time()
    report = {}
    if a.fixed_K is not None or a.init == "random":
        # fit a fixed K-part cut (or random init) (not using adaptive split)
        nodes = tree.cut(a.fixed_K or a.start_K)
        parts = tree.parts(nodes)
        prims = (init_from_parts(parts, L=a.L) if a.init == "pca" else random_init(parts, L=a.L, seed=a.seed))
        prims, info = fit_parts(prims, parts, cfg)
        report = dict(final_nodes=nodes, part_iou=dict(zip(nodes, part_iou(prims, parts).tolist())))
    else:
        # main path: adaptive split fitting
        start = [tree.root] if a.start_K == 1 else tree.cut(a.start_K)
        prims, nodes, report = adaptive_fit(tree, start, cfg, threshold=a.threshold, max_prims=a.max_prims,
                                            collapse=not a.no_collapse, cov_threshold=a.cov_threshold,
                                            cov_delta=a.cov_delta, log=log)
    timing["fit_s"] = time.time() - t0

    if a.refine:
        # refine all primitives jointly against the whole shape
        t0 = time.time()
        parts = tree.parts(nodes)
        ev0, _ = eval_union(prims, shape.mesh)
        report["before_refine"] = ev0
        rcfg = FitConfig(L=a.L, stage_degrees=(a.L,), stage_iters=(a.refine_iters,), lr=a.refine_lr,
                         occ_sharpness_start=15.0, occ_sharpness_end=15.0, lambda_smooth=a.lambda_smooth,
                         band_keep_positive=not a.no_band_keep_positive)
        prims, info = fit_parts(prims, parts, rcfg, mode="union")
        report["part_iou_after_refine"] = dict(zip(nodes, part_iou(prims, parts).tolist()))
        timing["refine_s"] = time.time() - t0
    timing["total_fit_s"] = time.time() - t_start

    # evaluation, result saving, and summary.json
    t0 = time.time()
    ev, pred_mesh = eval_union(prims, shape.mesh)
    timing["eval_s"] = time.time() - t0
    pred_mesh.export(f"{out}/full_mesh.obj")
    st = prims.state()
    np.savez(f"{out}/primitives.npz", **st, nodes=np.asarray(nodes))
    if not a.no_prim_meshes:
        for i, m in enumerate(prims.explicit_meshes()):
            m.export(f"{out}/primitive_{i:02d}.obj")
    summary = dict(shape=name, obj=a.obj, args=vars(a), frame=shape.frame, evaluation=ev, nodes=nodes,
                   n_params_per_prim=prims.n_params_per_prim(a.L), timing=timing,
                   report={k: v for k, v in report.items()})
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1, default=float)
    if "before_refine" in report:
        b = report["before_refine"]
        log(f"[run] before refine: IoU@128 {b['iou@128']:.4f} BiSurfIoU {b['bi_directional_surface_iou']:.4f} "
            f"CD {b['CD_AVG@2048']:.4f}")
    log(f"[run] {name} {a.tag}: IoU@128 {ev['iou@128']:.4f} BiSurfIoU {ev.get('bi_directional_surface_iou', 0):.4f} "
        f"CD {ev.get('CD_AVG@2048', float('nan')):.4f} prims {ev['n_prims']} floats {ev['n_floats']} "
        f"overlap {ev['overlap_amount']:.3f} fit {timing['total_fit_s']:.0f}s -> {out}")


if __name__ == "__main__":
    main()
