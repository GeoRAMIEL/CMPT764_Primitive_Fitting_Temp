"""
Fit SH primitive to a segmentation tree and refine its cut

Start with 1 primitive per node, then split poor fitted nodes if the orimitive budget allows so.
then optionally collapse splits that has small iou again. Surface coverage complements iou by 
detecting thin or poor fitted features.
"""
import torch as th

from .eval import part_iou, part_coverage
from .fit import fit_parts
from .init import init_from_parts
from .sh_primitive import SHPrimitives


@th.no_grad()
def union_iou_on_region(prims, parts_one):
    """
    measure union iou against 1 part, ignoring interior of other parts
    """
    shape = parts_one.shape
    pts = shape.sdf_grid_pts
    inside_shape = shape.sdf_grid.reshape(-1) <= 0
    labels = parts_one.labels(pts, inside_shape)[0]

    union_sdf = prims.ray_sdf(pts, chunk=200_000).min(0).values
    pred = (union_sdf <= 0) & (labels > 0)
    target = labels == 1

    intersect = (pred & target).sum()
    union = (pred | target).sum()

    return float(intersect) / max(float(union), 1.0)


def adaptive_fit(tree, start_nodes, cfg, threshold=0.8, max_prims=24, max_rounds=12,
                 collapse=True, min_gain=0.02, cov_threshold=0.95, cov_delta=0.05, log=print):
    fitted = {}      # keep parent fits, needs to be restored during collapse
    split_of = {}    # parent id -> child ids of each split
    frontier = list(start_nodes)
    accepted = []
    i = 0
    # fit all nodes at cuurrent frontier in 1 batch.
    while frontier and i < max_rounds:
        parts = tree.parts(frontier)
        prims = init_from_parts(parts, L=cfg.L)
        prims, info = fit_parts(prims, parts, cfg)
        ious = part_iou(prims, parts).tolist()
        covs = part_coverage(prims, parts, cov_delta).tolist()

        for i, node_id in enumerate(frontier):
            fitted[node_id] = dict(
                prim=prims.subset([i]), 
                iou=ious[i], 
                cov=covs[i], 
                round=i
            )
        score = ",".join(
            f"{n}:{v:.3f}/{c:.3f}" 
            for n, v, c in zip(frontier, ious, covs)
        )
        log(f"[split] round {i}: " + score + f" (IoU/coverage, {info['time_s']:.1f}s)")

        # decide splits, worst first, within the budget
        nxt = []
        prim_count = len(accepted) + len(frontier)
        for i in sorted(range(len(frontier)), key=lambda i: ious[i]):
            node_id = frontier[i]
            children = tree.children(node_id)
            bad = ious[i] < threshold or covs[i] < cov_threshold
            new_count = prim_count - 1 + len(children)
            if bad and children and new_count <= max_prims:
                split_of[node_id] = children
                nxt += children
                prim_count = new_count
            else:
                accepted.append(node_id)
        frontier = nxt
        i += 1

    accepted += frontier  # budget/round limit hit with unfitted children
    assert all(n in fitted for n in accepted), "max_rounds reached before fitting all children"

    def leaves_of(node_id):
        """
        collect fitted leaves below a node in current cut
        """
        if node_id not in split_of:
            return [node_id]

        leaves = []
        for c in split_of[node_id]:
            leaves += leaves_of(c)
        return leaves

    # reconsider splits bottomup, use original parent fit
    collapsed = []
    if collapse:
        # deepest splits first
        for node_id in sorted(split_of, key=lambda n: -tree.depth(n)):
            leaves = leaves_of(node_id)
            child_prims = SHPrimitives.concat([fitted[n]["prim"] for n in leaves])
            child_iou = union_iou_on_region(child_prims, tree.parts([node_id]))
            parent_iou = fitted[node_id]["iou"]

            if child_iou < parent_iou + min_gain:
                log(f"[split] collapse node {node_id}: parent {fitted[node_id]['iou']:.3f} vs "
                    f"{len(leaves)} children {child_iou:.3f}")
                del split_of[node_id]
                collapsed.append(node_id)
            else:
                fitted[node_id]["children_iou"] = child_iou

    # collect final cut & get report field used by run.py
    final_nodes = []
    for root in start_nodes:
        final_nodes += leaves_of(root)

    prims = SHPrimitives.concat([fitted[n]["prim"] for n in final_nodes])
    all_fitted = {
        node: dict(iou=fit["iou"], cov=fit["cov"], round=fit["round"], children_iou=fit.get("children_iou"))
        for node, fit in fitted.items()
    }
    report = dict(
        final_nodes=final_nodes, 
        part_iou={n: fitted[n]["iou"] for n in final_nodes},
        part_coverage={n: fitted[n]["cov"] for n in final_nodes},
        splits={n: c for n, c in split_of.items()}, 
        collapsed=collapsed, 
        rounds=i,
        all_fitted=all_fitted
    )
    return prims, final_nodes, report
