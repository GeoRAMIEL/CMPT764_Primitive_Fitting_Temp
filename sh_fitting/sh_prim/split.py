"""Adaptive tree cut: one SH primitive per part, refined where the fit is poor.

Fitting starts from a cut of the segmentation tree (e.g. the root alone) and runs in rounds.
Each round fits one primitive per node of the current cut, all in one batch, and scores it:
    part IoU: the primitive vs. its part. Other parts' interiors are ignored; volume outside
        the shape counts against it.
    surface coverage: the fraction of the part's surface samples near the primitive. This
        catches thin features (a tail, a snout) that barely change the IoU.

A node that scores low on either is replaced by its children (PartField children, or a
geometric 2-means split below the tree's leaves) while the primitive budget allows. Rounds stop
when no node is split, or at max_rounds, where splits whose children were never fitted are
undone.

Then, optionally, splits are revisited deepest first: a split is undone when the union of its
children's primitives does not beat the parent's own primitive on the parent's part by min_gain.

union_iou_on_region: IoU of a union of primitives against one part.
adaptive_fit: the procedure above.
"""

from collections.abc import Callable, Sequence

import torch

from .eval import part_iou, part_coverage
from .fit import FitConfig, fit_parts
from .init import init_from_parts
from .sh_primitive import SHPrimitives
from .targets import PartSet
from .segment_adapter import PartFieldTree


@torch.no_grad()
def union_iou_on_region(primitives: SHPrimitives, part: PartSet) -> float:
    """IoU of the union of `primitives` against a single part.

    Only grid points inside the part or outside the shape are scored. Points inside
    other parts of the shape are ignored, so the union may extend into neighbouring
    parts without penalty, but volume sticking out of the shape is penalised.

    Args:
        primitives: Any number of primitives; only their union is evaluated.
        part: A PartSet holding exactly one part (K == 1).

    Returns:
        The IoU in [0, 1]; 0 if both the union and the part are empty.
    """
    assert part.K == 1, f"expected a single part, got K={part.K}"
    shape = part.shape
    pts = shape.sdf_grid_pts
    inside_shape = shape.sdf_grid.reshape(-1) <= 0
    labels = part.labels(pts, inside_shape)[0]  # 1: in part, 0: outside shape, -1: other parts

    union_sdf = primitives.ray_sdf(pts, chunk=200_000).min(dim=0).values
    scored = labels >= 0
    pred = (union_sdf <= 0) & scored
    target = labels == 1

    intersect = (pred & target).sum()
    union = (pred | target).sum()
    return float(intersect) / max(float(union), 1.0)


def adaptive_fit(
    tree: PartFieldTree,
    start_nodes: Sequence[int],
    cfg: FitConfig,
    threshold: float = 0.8,
    max_prims: int = 24,
    max_rounds: int = 12,
    collapse: bool = True,
    min_gain: float = 0.02,
    cov_threshold: float = 0.95,
    cov_delta: float = 0.05,
    log: Callable[[str], None] = print,
) -> tuple[SHPrimitives, list[int], dict]:
    """Fits one SH primitive per node of a tree cut, refining the cut where fits are poor.

    Each round fits every node of the frontier in one batch. A node is split into its
    children when its IoU is below `iou_threshold` or its coverage is below
    `cov_threshold`, worst IoU first, while the total primitive count stays within
    `max_prims`. If `collapse` is set, splits are then revisited deepest first and undone
    when the children's union does not beat the parent's own fit by `min_gain`.

    Args:
        tree: Segmentation tree providing parts(), children() and depth().
        start_nodes: The initial cut, e.g. [tree.root].
        cfg: Fitting config passed to fit_parts.
        threshold: Split a node whose part IoU is below this.
        max_prims: Maximum total number of primitives in the cut.
        max_rounds: Maximum number of fit-and-split rounds.
        collapse: Whether to undo splits that do not pay off.
        min_gain: IoU gain the children's union needs over the parent to keep a split.
        cov_threshold: Split a node whose surface coverage is below this.
        cov_delta: Distance within which a surface sample counts as covered.
        log: Called with one progress line per round and per collapse.

    Returns:
        A tuple (prims, final_nodes, report):
            prims: The fitted primitives of the final cut, in final_nodes order.
            final_nodes: Node ids of the final cut.
            report: A dict with keys final_nodes, part_iou, part_coverage (per final
                node), splits (parent -> children, kept splits only), collapsed (undone
                splits), rounds, and all_fitted (iou/cov/round/children_iou of every
                fitted node, including parents).
    """
    fitted = {}      # keep parent fits, needs to be restored during collapse
    split_of = {}    # parent id -> child ids of each split
    frontier = list(start_nodes)
    accepted = []
    round_idx = 0
    while frontier and round_idx < max_rounds:
        # fit all nodes of the current frontier in 1 batch
        parts = tree.parts(frontier)
        batch_prims = init_from_parts(parts, L=cfg.L)
        batch_prims, info = fit_parts(batch_prims, parts, cfg)
        ious = part_iou(batch_prims, parts).tolist()
        covs = part_coverage(batch_prims, parts, cov_delta).tolist()

        for i, node_id in enumerate(frontier):
            fitted[node_id] = dict(
                prim=batch_prims.subset([i]),
                iou=ious[i],
                cov=covs[i],
                round=round_idx
            )
        score_str = ",".join(
            f"{n}:{v:.3f}/{c:.3f}"
            for n, v, c in zip(frontier, ious, covs)
        )
        log(f"[split] round {round_idx}: " + score_str + f" (IoU/coverage, {info['time_s']:.1f}s)")

        # decide splits, worst first, within the budget
        next_frontier = []
        prim_count = len(accepted) + len(frontier)
        for node_id, iou, cov in sorted(zip(frontier, ious, covs), key=lambda t: t[1]):
            children = tree.children(node_id)
            needs_split = iou < threshold or cov < cov_threshold
            new_count = prim_count - 1 + len(children)
            if needs_split and children and new_count <= max_prims:
                split_of[node_id] = children
                next_frontier += children
                prim_count = new_count
            else:
                accepted.append(node_id)
        frontier = next_frontier
        round_idx += 1

    if frontier:
        # max_rounds hit: the last round's children were never fitted. Undo those splits
        # and keep their parents, which were fitted in the previous round.
        unfitted = set(frontier)
        undone = [parent for parent, children in split_of.items() if unfitted.intersection(children)]
        for parent in undone:
            del split_of[parent]
        accepted += undone
        log(f"[split] max_rounds={max_rounds} reached: undid unfitted splits of nodes {undone}")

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
        for node_id in sorted(split_of, key=tree.depth, reverse=True):
            leaves = leaves_of(node_id)
            child_prims = SHPrimitives.concat([fitted[n]["prim"] for n in leaves])
            child_iou = union_iou_on_region(child_prims, tree.parts([node_id]))
            parent_iou = fitted[node_id]["iou"]

            if child_iou < parent_iou + min_gain:
                log(f"[split] collapse node {node_id}: parent {parent_iou:.3f} vs "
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
        splits=dict(split_of),
        collapsed=collapsed,
        rounds=round_idx,
        all_fitted=all_fitted
    )
    return prims, final_nodes, report
