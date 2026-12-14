"""Evaluation metrics for primitive fits.

The module's eval_union reproduces SuperFit's `eval_shape` (superfit/algos/eval_tools.py)
but uses the hard-min union of our primitives' ray SDFs; SuperFit evaluates a geolipi program.
Every other step uses SuperFit's own helpers and conventions, so numbers are comparable
with outputs/superfit_default and outputs/partwise_resfit.
EMD and eval_shape's partition statistics are not reproduced.

part_iou and part_coverage are our own per-part metrics, used by the adaptive split.
"""

import torch
import trimesh
import cubvh
from geolipi.torch_compute import Sketcher
from superfit.algos.eval_tools import RESOLUTIONS, CD_RES, CD_MULTIPLIER
from superfit.optim.measures import get_iou, get_iou_set
from superfit.optim.utils import sample_surface_proximal_points, get_sdf_and_gradients
from superfit.utils.mesh_sdf import sdf_to_mesh, renorm_target_sdf, target_cleanup, get_target_cubvh
from superfit.utils.config import AlgorithmConfig as AlgConf, reset_eval_seeds
from .sh_primitive import SHPrimitives          # Type hint
from .targets import PartSet                    # Type hint

### Internal constants within this module
_SDF_CHUNK = 200_000                 # points per ray_sdf batch, bounds GPU memory
_SUPERFIT_PARAMS_PER_FLOAT = 4       # SuperFit's get_param_cost counts 4 per float


### Helper functions within this module
def _union_sdf(primitives: SHPrimitives, x: torch.Tensor, chunk: int = _SDF_CHUNK) -> torch.Tensor:
    """Hard-min union of the primitives' ray SDFs. x: [N,3] -> [N]."""
    return primitives.ray_sdf(x, chunk=chunk).min(0).values


def _sample_surface(
        mesh: trimesh.Trimesh,
        n_points: int,
        jitter: float,
        device: torch.device
    ) -> torch.Tensor:
    """Use SuperFit's surface sampler and return a float tensor."""
    points = sample_surface_proximal_points(mesh, n_points=n_points, jitter_sigma=jitter)
    return torch.from_numpy(points).float().to(device)


def _surface_proximal_iou(
        primitives: SHPrimitives,
        sample_mesh: trimesh.Trimesh,
        target_mesh: trimesh.Trimesh,
        device: torch.device
    ) -> float:
    """Get IoU between union and target, on jittered samples near sample_mesh's surface."""
    points = _sample_surface(
        sample_mesh,
        AlgConf.N_SURFACE_POINTS_EVAL,
        AlgConf.SURFACE_ADJ_PERTURBATION_SCALE,
        device
    )
    gt_sdf, _ = get_sdf_and_gradients(points, target_mesh)
    return get_iou(gt_sdf <= 0, _union_sdf(primitives, points) <= 0).item()


def _chamfer_metrics(target: torch.Tensor, pred: torch.Tensor) -> dict[str, float]:
    """Chamfer distances (squared, x CD_MULTIPLIER) and SuperFit's iqr_hausdorff."""
    sq_dist = torch.cdist(pred, target, p=2) ** 2       # Shape: [N_pred, N_target]
    pred_to_target = sq_dist.min(1).values              # CD_1: nearest target point per pred point
    target_to_pred = sq_dist.min(0).values              # CD_2: nearest pred point per target point
    return {
        f"CD_1_MEAN@{CD_RES}": pred_to_target.mean().item() * CD_MULTIPLIER,
        f"CD_2_MEAN@{CD_RES}": target_to_pred.mean().item() * CD_MULTIPLIER,
        f"CD_AVG@{CD_RES}": (pred_to_target.mean() + target_to_pred.mean()).item() / 2 * CD_MULTIPLIER,
        # SuperFit's name: mean of the two 95th-percentile *squared* distances, not an interquartile range.
        "iqr_hausdorff": (
            (torch.quantile(pred_to_target, 0.95) + torch.quantile(target_to_pred, 0.95)) / 2
        ).item(),
    }


@torch.no_grad()
def eval_union(
        primitives: SHPrimitives,
        target_mesh: trimesh.Trimesh,
        n_floats: int | None = None,
        res: int | None = None
    ) -> tuple[dict[str, float], trimesh.Trimesh]:
    """Evaluate the union of primitives against the target_mesh with SuperFit's eval_shape metrics.

    Args:
        primitives: SHPrimitives with K primitives
        target_mesh: Watertight target mesh in SuperFit's [-1, 1]^3 frame
        n_floats: Parameter count to report;
                    default if None provided: K * primitives.n_params_per_prim(L)
        res: Grid resolution for the volumetric IoU and meshing;
                default if None provided: RESOLUTIONS[0] from SuperFit

    Returns:
        metrics: A dict {str, float} with the metric name and float value for that metric. If the mesh is empty,
                then returns with mesh-based metrics missing and empty_prediction=True
        pred_mesh: A FlexiCubes mesh of the predicted union
    """

    # As in SuperFit's eval_shape. sample_surface_proximal_points also reseeds on every call, but
    # trimesh>=4's sample_surface ignores the global numpy seed, so sample-based metrics still vary
    # slightly between runs (~1e-3 on IoU/CD); grid metrics, counts and overlap are deterministic.
    reset_eval_seeds()
    if res is None:
        res = RESOLUTIONS[0]
    if n_floats is None:
        n_floats = primitives.n_prims * primitives.n_params_per_prim(primitives.max_degree)
    metrics = {
        # Add parameter counts independent of predictions
        "n_prims": primitives.n_prims,
        "n_floats": int(n_floats),
        "n_params": int(_SUPERFIT_PARAMS_PER_FLOAT * n_floats),
    }

    # Volumetric IoU on the res^3 grid
    sketcher = Sketcher(resolution=res, n_dims=3)
    grid_pts = sketcher.get_base_coords()
    device = grid_pts.device
    target_sdf = get_target_cubvh(target_mesh, sketcher)
    target_sdf = target_cleanup(target_sdf, sketcher)
    target_sdf = renorm_target_sdf(target_sdf, sketcher)
    per_prim_sdf = primitives.ray_sdf(grid_pts, chunk=_SDF_CHUNK)    # [K,N], kept for overlap_amount
    pred_sdf = per_prim_sdf.min(0).values                            # union, as in _union_sdf
    metrics[f"iou@{res}"] = get_iou(target_sdf <= 0, pred_sdf <= 0).item()

    # Surface-proximal IoU, sampled near the target and near the prediction
    iou_gt = _surface_proximal_iou(primitives, target_mesh, target_mesh, device)
    metrics["iou_gt_surface_proximal"] = iou_gt

    # Mesh the predicted union SDF
    pred_mesh: trimesh.Trimesh = sdf_to_mesh(pred_sdf, sketcher)

    # Overlap: fraction of occupied voxels inside more than one primitive
    n_inside = (per_prim_sdf <= 0).float().sum(0)            # [N] primitives containing each voxel
    occupied = (n_inside > 0).float().sum()
    metrics["overlap_amount"] = ((n_inside > 1).float().sum() / (occupied + 1e-6)).item()  # 1e-6: empty union

    # If empty mesh, don't bother with rest of the calculations
    if pred_mesh.faces.shape[0] == 0:
        metrics["empty_prediction"] = True
        return metrics, pred_mesh

    # Predicted IoU mesh metrics
    iou_pred = _surface_proximal_iou(primitives, pred_mesh, target_mesh, device)
    metrics["iou_pred_surface_proximal"] = iou_pred
    metrics["bi_directional_surface_iou"] = (iou_gt + iou_pred) / 2

    # Mean (absolute value) SDF of the predicted mesh at target surface points
    target_surf_points = _sample_surface(target_mesh, AlgConf.N_SURFACE_POINTS_EVAL, 0.0, device)
    dist, _ = get_sdf_and_gradients(target_surf_points, pred_mesh)
    metrics["mean_sdf_delta"] = dist.abs().mean().item()

    # Chamfer
    target_points = _sample_surface(target_mesh, CD_RES, 0.0, device)
    pred_points = _sample_surface(pred_mesh, CD_RES, 0.0, device)
    metrics.update(_chamfer_metrics(target_points, pred_points))

    return metrics, pred_mesh


@torch.no_grad()
def part_iou(primitives: SHPrimitives, parts: PartSet) -> torch.Tensor:
    """Calculates the per-part IoU between a primitive and its matching target part.

    Uses a dense SDF grid to calculate where primitive k's SDF <= 0 compared with part k.
    Voxels in the shape but in a different part are ignored.
    Voxels outside the shape count against IoU.

    Args:
        primitives: SHPrimitives with K primitives
        parts: A PartSet with K parts matched with primitives by index

    Returns:
        A float tensor of shape [K] with IoU values with range [0, 1]
    """
    assert primitives.n_prims == parts.K, f"{primitives.n_prims} primitives vs {parts.K} parts"
    shape = parts.shape
    pts = shape.sdf_grid_pts
    inside = shape.sdf_grid.reshape(-1) <= 0
    labels = parts.labels(pts, inside)          # 1 = inside part k, 0 = outside, -1 = different part
    pred = (primitives.ray_sdf(pts, chunk=_SDF_CHUNK) <= 0) & (labels >= 0)
    target = labels == 1
    return get_iou_set(pred, target)


@torch.no_grad()
def part_coverage(primitives: SHPrimitives, parts: PartSet, delta: float = 0.05) -> torch.Tensor:
    """Find fraction of each part's outer-surface lying near its associated primitive.

    For any part k, take the shape's surface samples that fall within part k
    (from the original mesh where faces exposed by cutting the shape into parts are not sampled).
    Find the samples' unsigned distance (<= delta) to primitive k's explicit triangle mesh.
    This catches thin features that barely impact IoU but heavily impact Chamfer distance.
    A part with no surface samples is given a value of 1.0.

    Args:
        primitives: SHPrimitives with K primitives
        parts: A PartSet with K parts matched with primitives by index
        delta: Distance threshold in the normalized fitting frame

    Returns:
        [K] float tensor: fraction of part k's samples within `delta` of primitive k's
        explicit triangle mesh (unsigned distance), in [0, 1]
    """
    assert primitives.n_prims == parts.K, f"{primitives.n_prims} primitives vs {parts.K} parts"
    surf_pts = parts.shape.surf_pts
    in_part = parts.member(surf_pts)    # Shape: [K, N] bool
    vertices, faces = primitives.explicit_vertices()    # Shapes: [K, V, 3], [F, 3]
    faces = torch.as_tensor(faces, device=vertices.device, dtype=torch.int32)
    coverage = torch.ones(primitives.n_prims, device=surf_pts.device)
    for k in range(primitives.n_prims):
        points = surf_pts[in_part[k]]
        if len(points) == 0:
            # Keep 1.0 already in tensor
            continue
        bvh = cubvh.cuBVH(vertices[k], faces)
        distance, _, _ = bvh.unsigned_distance(points, return_uvw=False)
        coverage[k] = (distance <= delta).float().mean()
    return coverage
