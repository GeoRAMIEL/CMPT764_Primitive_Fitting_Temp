"""Evaluation, metric-for-metric the same as SuperFit's `eval_shape`
(superfit/algos/eval_tools.py), so numbers are comparable with outputs/superfit_default and
outputs/partwise_resfit. SuperFit evaluates a geolipi program; we evaluate the hard-min union of
our primitives' ray SDFs instead. Everything else calls SuperFit's own helpers (imported, unchanged):
target grid = get_target_cubvh + target_cleanup + renorm_target_sdf, predicted mesh = FlexiCubes
`sdf_to_mesh` of the 128^3 prediction, the same seeded surface samplers.

Metrics kept: iou@128, iou_gt/pred_surface_proximal, bi_directional_surface_iou, mean_sdf_delta,
CD_1/2/AVG@2048 (x100, squared distances, as SuperFit), iqr_hausdorff, n_prims, overlap_amount.
Parameter counts: `n_floats` = our minimal count (9 + (L+1)^2 - 4 per primitive);
`n_params` = 4 * n_floats, SuperFit's convention (get_param_cost counts 4 per float).
EMD and the partition statistics of eval_shape are not reproduced.
"""
import time

import torch as th
from geolipi.torch_compute import Sketcher

from superfit.algos.eval_tools import RESOLUTIONS, CD_RES, CD_MULTIPLIER
from superfit.optim.measures import get_iou
from superfit.optim.utils import sample_surface_proximal_points, get_sdf_and_gradients
from superfit.utils.mesh_sdf import sdf_to_mesh, renorm_target_sdf, target_cleanup, get_target_cubvh
from superfit.utils.config import AlgorithmConfig as AlgConf, reset_eval_seeds


def union_sdf(prims, x, chunk=200_000):
    return prims.ray_sdf(x, chunk=chunk).min(0).values


@th.no_grad()
def eval_union(prims, target_mesh, n_floats=None, res=None):
    reset_eval_seeds()
    out = {}
    res = res or RESOLUTIONS[0]
    sk = Sketcher(resolution=res, n_dims=3)
    coords = sk.get_base_coords()
    target = get_target_cubvh(target_mesh, sk)
    target = target_cleanup(target, sk)
    target = renorm_target_sdf(target, sk)
    prim_sdf = prims.ray_sdf(coords, chunk=200_000)  # [K,N]
    output = prim_sdf.min(0).values
    out[f"iou@{res}"] = get_iou((target <= 0).float(), (output <= 0).float()).item()
    dev = coords.device
    sf = lambda p: union_sdf(prims, p)

    samples = th.from_numpy(sample_surface_proximal_points(
        target_mesh, n_points=AlgConf.N_SURFACE_POINTS_EVAL, jitter_sigma=AlgConf.SURFACE_ADJ_PERTURBATION_SCALE)).float().to(dev)
    gt_sdf, _ = get_sdf_and_gradients(samples, target_mesh)
    out["iou_gt_surface_proximal"] = get_iou((gt_sdf <= 0).float(), (sf(samples) <= 0).float()).item()

    pred_mesh = sdf_to_mesh(output, sk)
    if pred_mesh.faces.shape[0] == 0:
        out["empty_prediction"] = True
        return out, pred_mesh
    samples = th.from_numpy(sample_surface_proximal_points(
        pred_mesh, n_points=AlgConf.N_SURFACE_POINTS_EVAL, jitter_sigma=AlgConf.SURFACE_ADJ_PERTURBATION_SCALE)).float().to(dev)
    gt_sdf, _ = get_sdf_and_gradients(samples, target_mesh)
    out["iou_pred_surface_proximal"] = get_iou((gt_sdf <= 0).float(), (sf(samples) <= 0).float()).item()
    out["bi_directional_surface_iou"] = (out["iou_gt_surface_proximal"] + out["iou_pred_surface_proximal"]) / 2

    surf = th.from_numpy(sample_surface_proximal_points(target_mesh, n_points=AlgConf.N_SURFACE_POINTS_EVAL,
                                                        jitter_sigma=0.0)).float().to(dev)
    d, _ = get_sdf_and_gradients(surf, pred_mesh)
    out["mean_sdf_delta"] = d.abs().mean().item()

    a = th.from_numpy(sample_surface_proximal_points(target_mesh, n_points=CD_RES, jitter_sigma=0.0)).float().to(dev)
    b = th.from_numpy(sample_surface_proximal_points(pred_mesh, n_points=CD_RES, jitter_sigma=0.0)).float().to(dev)
    cd = th.cdist(b, a, p=2) ** 2
    cd1, cd2 = cd.min(1).values, cd.min(0).values
    out[f"CD_1_MEAN@{CD_RES}"] = cd1.mean().item() * CD_MULTIPLIER
    out[f"CD_2_MEAN@{CD_RES}"] = cd2.mean().item() * CD_MULTIPLIER
    out[f"CD_AVG@{CD_RES}"] = (cd1.mean() + cd2.mean()).item() / 2 * CD_MULTIPLIER
    out["iqr_hausdorff"] = ((th.quantile(cd1, 0.95) + th.quantile(cd2, 0.95)) / 2).item()

    out["n_prims"] = prims.K
    if n_floats is None:
        n_floats = prims.K * prims.n_params_per_prim(prims.L)
    out["n_floats"] = int(n_floats)
    out["n_params"] = int(4 * n_floats)
    occ = (prim_sdf <= 0).float().sum(0)
    out["overlap_amount"] = ((occ > 1).float().sum() / ((occ > 0).float().sum() + 1e-6)).item()
    return out, pred_mesh


@th.no_grad()
def part_iou(prims, parts, res=None):
    """IoU of primitive k vs part k on the part-SDF grid, over cared voxels (inside other parts
    = don't care). Used by the adaptive split."""
    shape = parts.shape
    pts = shape.sdf_grid_pts
    inside = shape.sdf_grid.reshape(-1) <= 0
    lab = parts.labels(pts, inside)
    f = prims.ray_sdf(pts, chunk=200_000)
    care = lab >= 0
    pred = (f <= 0) & care
    tgt = lab == 1
    return (pred & tgt).sum(1).float() / (pred | tgt).sum(1).float().clamp_min(1)


@th.no_grad()
def part_coverage(prims, parts, delta=0.05):
    """Fraction of part k's own surface samples (on the shape's outer surface, cut faces excluded)
    within `delta` of primitive k's explicit surface. Catches thin protrusions (tails, fingertips)
    that barely move the part IoU but dominate Chamfer distance."""
    import cubvh
    shape = parts.shape
    owner = parts.member(shape.surf_pts)
    v, faces = prims.explicit_vertices(2562)
    out = []
    for k in range(prims.K):
        p = shape.surf_pts[owner[k]]
        if p.shape[0] == 0:
            out.append(1.0)
            continue
        bvh = cubvh.cuBVH(v[k], th.as_tensor(faces, device=v.device).int())
        d, _, _ = bvh.unsigned_distance(p, return_uvw=False)
        out.append(float((d <= delta).float().mean()))
    return th.tensor(out)
