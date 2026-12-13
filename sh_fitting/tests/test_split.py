"""Handoff sanity test 6: a non-star U shape gets a low single-primitive IoU, and the adaptive
split (geometric 2-means splits, no segmenter) recovers it. Run: python tests/test_split.py"""
import os
import sys

import torch as th

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from sanity_fits import shapes, mesh_from_sdf  # noqa: E402
from sh_prim.targets import ShapeTarget, ResFitSampling  # noqa: E402
from sh_prim.segment_adapter import GeometricTree  # noqa: E402
from sh_prim.fit import fixed_degree_config  # noqa: E402
from sh_prim.split import adaptive_fit  # noqa: E402
from sh_prim.eval import eval_union  # noqa: E402


def test_U_split():
    th.manual_seed(0)
    mesh = mesh_from_sdf(shapes()["U"])
    shape = ShapeTarget(mesh, ResFitSampling(n_surface=50_000))
    tree = GeometricTree(shape)
    cfg = fixed_degree_config(3, 150, verbose=False)
    prims, nodes, rep = adaptive_fit(tree, [tree.root], cfg, threshold=0.85, max_prims=8)
    ev, _ = eval_union(prims, mesh)
    root_iou = rep["all_fitted"][tree.root]["iou"]
    print(f"  root part IoU {root_iou:.3f} -> {len(nodes)} prims, union IoU@128 {ev['iou@128']:.3f}")
    assert root_iou < 0.7 and len(nodes) >= 3 and ev["iou@128"] > 0.85


if __name__ == "__main__":
    test_U_split()
    print("OK")
