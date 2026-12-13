"""Adaptive split down the segmentation tree (handoff Step D; our code).

Start from a cut of the tree (default: the root, i.e. one primitive for the whole shape). Fit one
SH primitive per node (all nodes of a round in one batch). A node whose part IoU (primitive vs part,
other parts' interiors ignored) is below `threshold`, or whose surface coverage (fraction of the
part's outer-surface samples within `cov_delta` of its primitive) is below `cov_threshold`, is
replaced by its children (PartField children, or a geometric 2-means split below the tree's leaves)
if the primitive budget allows; repeat. Coverage catches thin protrusions (tail, snout) that
barely change the IoU but dominate Chamfer distance. This is a fitting-aware tree cut: a part stays whole when one
star-shaped primitive explains it (e.g. the rod), and is refined where it is not star-shaped.

Optional collapse (bottom-up): if the children's union does not beat the parent's own primitive on
the parent's region by `min_gain`, the split is undone.
"""
import torch as th

from .eval import part_iou, part_coverage
from .fit import fit_parts
from .init import init_from_parts
from .sh_primitive import SHPrimitives


@th.no_grad()
def union_iou_on_region(prims, parts_one):
    """IoU of the union of `prims` vs the single part in `parts_one`, other parts ignored."""
    shape = parts_one.shape
    pts = shape.sdf_grid_pts
    lab = parts_one.labels(pts, shape.sdf_grid.reshape(-1) <= 0)[0]
    f = prims.ray_sdf(pts, chunk=200_000).min(0).values
    care = lab >= 0
    pred = (f <= 0) & care
    tgt = lab == 1
    return float((pred & tgt).sum()) / max(float((pred | tgt).sum()), 1.0)


def adaptive_fit(tree, start_nodes, cfg, threshold=0.8, max_prims=24, max_rounds=12,
                 collapse=True, min_gain=0.02, cov_threshold=0.95, cov_delta=0.05, log=print):
    fitted = {}      # nid -> dict(prim=SHPrimitives(K=1), iou=float, round=int)
    split_of = {}    # nid -> children
    frontier = list(start_nodes)
    accepted = []
    rnd = 0
    while frontier and rnd < max_rounds:
        parts = tree.parts(frontier)
        prims = init_from_parts(parts, L=cfg.L)
        prims, info = fit_parts(prims, parts, cfg)
        ious = part_iou(prims, parts).tolist()
        covs = part_coverage(prims, parts, cov_delta).tolist()
        for i, nid in enumerate(frontier):
            fitted[nid] = dict(prim=prims.subset([i]), iou=ious[i], cov=covs[i], round=rnd)
        log(f"[split] round {rnd}: " + ", ".join(f"{n}:{v:.3f}/{c:.3f}" for n, v, c in zip(frontier, ious, covs))
            + f" (IoU/coverage, {info['time_s']:.1f}s)")
        # decide splits, worst first, within the budget
        nxt = []
        n_now = len(accepted) + len(frontier)
        for i in sorted(range(len(frontier)), key=lambda i: ious[i]):
            nid = frontier[i]
            ch = tree.children(nid)
            bad = ious[i] < threshold or covs[i] < cov_threshold
            if bad and ch and n_now - 1 + len(ch) <= max_prims:
                split_of[nid] = ch
                nxt += ch
                n_now += len(ch) - 1
            else:
                accepted.append(nid)
        frontier = nxt
        rnd += 1
    accepted += frontier  # budget/round limit hit with unfitted children: should not happen
    assert all(n in fitted for n in accepted), "max_rounds reached before fitting all children"

    def leaves_of(nid):
        if nid in split_of:
            return [x for c in split_of[nid] for x in leaves_of(c)]
        return [nid]

    collapsed = []
    if collapse:
        # deepest splits first
        for nid in sorted(split_of, key=lambda n: -tree.depth(n)):
            if nid not in split_of:
                continue
            leaves = leaves_of(nid)
            child_prims = SHPrimitives.concat([fitted[n]["prim"] for n in leaves])
            iou_children = union_iou_on_region(child_prims, tree.parts([nid]))
            if iou_children < fitted[nid]["iou"] + min_gain:
                log(f"[split] collapse node {nid}: parent {fitted[nid]['iou']:.3f} vs "
                    f"{len(leaves)} children {iou_children:.3f}")
                del split_of[nid]
                collapsed.append(nid)
            else:
                fitted[nid]["children_iou"] = iou_children

    final = [x for r in start_nodes for x in leaves_of(r)]
    prims = SHPrimitives.concat([fitted[n]["prim"] for n in final])
    report = dict(final_nodes=final, part_iou={n: fitted[n]["iou"] for n in final},
                  part_coverage={n: fitted[n]["cov"] for n in final},
                  splits={n: c for n, c in split_of.items()}, collapsed=collapsed, rounds=rnd,
                  all_fitted={n: dict(iou=v["iou"], cov=v["cov"], round=v["round"], children_iou=v.get("children_iou"))
                              for n, v in fitted.items()})
    return prims, final, report
