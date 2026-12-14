"""Handoff §5 sanity fits on synthetic shapes (run: python tests/sanity_fits.py [--quick]).

Each shape is an analytic SDF -> marching cubes -> mesh, then the same ShapeTarget / fit / eval
path as real shapes. Prints IoU after each degree stage and SuperFit-style metrics, and writes
results + meshes to outputs/sh_fitting/sanity/.
  1 sphere            -> c ~ 0, isotropic s, IoU ~ 1
  2 rotated ellipsoid -> recovered by the affine stage alone
  3 peanut            -> needs l >= 2: IoU should jump when l = 2 is unlocked
  4 cube              -> rounded fit (known limitation); IoU vs L
  6 U shape (non-star)-> low single-primitive IoU; 3 parts fix it (split test in test_split)
"""
import argparse
import json
import os
import sys

import numpy as np
import torch as th
import trimesh
from skimage.measure import marching_cubes

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from sh_prim.targets import ShapeTarget, WholeShapePart, ResFitSampling  # noqa: E402
from sh_prim.init import init_from_parts  # noqa: E402
from sh_prim.fit import fixed_degree_config, fit_parts  # noqa: E402
from sh_prim.eval import eval_union  # noqa: E402
from sh_prim.sh_primitive import rot6d_to_matrix  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "outputs", "sh_fitting", "sanity")


def box_sdf(p, h):
    q = np.abs(p) - h
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def shapes():
    R = rot6d_to_matrix(th.tensor([[1.0, 0.4, -0.2, -0.3, 1.0, 0.5]])).numpy()[0]
    return {
        "sphere": lambda p: np.linalg.norm(p, axis=-1) - 0.6,
        "ellipsoid": lambda p: (np.linalg.norm((p @ R) / np.array([0.75, 0.4, 0.25]), axis=-1) - 1)
        * 0.25,  # sign/zero set only; mesh is re-distanced by the BVH
        "peanut": lambda p: smin(np.linalg.norm(p - [0.38, 0, 0], axis=-1) - 0.38,
                                 np.linalg.norm(p + [0.38, 0, 0], axis=-1) - 0.38, 0.15),
        "cube": lambda p: box_sdf(p, np.array([0.5, 0.5, 0.5])),
        "U": lambda p: np.minimum.reduce([box_sdf(p - [-0.5, 0.15, 0], [0.15, 0.55, 0.3]),
                                          box_sdf(p - [0.5, 0.15, 0], [0.15, 0.55, 0.3]),
                                          box_sdf(p - [0, -0.55, 0], [0.65, 0.15, 0.3])]),
    }


def mesh_from_sdf(fn, res=160):
    g = np.linspace(-1, 1, res)
    P = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1)
    v, f, _, _ = marching_cubes(fn(P.reshape(-1, 3)).reshape(res, res, res), 0.0)
    v = v / (res - 1) * 2 - 1
    m = trimesh.Trimesh(v, f[:, ::-1], process=True)  # skimage winding is inward for this sign
    if m.volume < 0:
        m.invert()
    assert m.is_watertight
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="100 its per stage")
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    th.manual_seed(0)
    np.random.seed(0)
    results = {}
    for name, fn in shapes().items():
        if a.only and name not in a.only:
            continue
        print(f"=== {name}")
        mesh = mesh_from_sdf(fn)
        mesh.export(f"{OUT}/{name}_target.obj")
        shape = ShapeTarget(mesh, ResFitSampling(n_surface=50_000))
        parts = WholeShapePart(shape)
        prims = init_from_parts(parts, L=a.L)
        cfg = fixed_degree_config(a.L, 100 if a.quick else 250, verbose=False)
        prims, info = fit_parts(prims, parts, cfg)
        # train IoU at the end of each stage (from the history)
        stage_iou = {}
        for h in info["history"]:
            stage_iou[h["degree"]] = max(stage_iou.get(h["degree"], 0), h["iou"][0])
        ev, pred_mesh = eval_union(prims, mesh)
        st = prims.state()
        rec = dict(stage_train_iou=stage_iou, eval=ev, best_degree=info["best_degree"][0],
                   s=st["scale"][0].tolist(), coeff_norm=float(np.linalg.norm(st["sh_coeffs"][0])), time_s=info["time_s"])
        results[name] = rec
        print(f"  train IoU by stage {' '.join(f'l<={d}:{v:.4f}' for d, v in stage_iou.items())}")
        print(f"  eval IoU@128 {ev['iou@128']:.4f} BiSurfIoU {ev.get('bi_directional_surface_iou', 0):.4f} "
              f"CD {ev.get('CD_AVG@2048', float('nan')):.4f} | s {np.round(st['scale'][0], 3)} |c| {rec['coeff_norm']:.3f} "
              f"| {info['time_s']:.1f}s")
        prims.explicit_meshes()[0].export(f"{OUT}/{name}_fit_L{a.L}.obj")
    json.dump(results, open(f"{OUT}/results_L{a.L}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
