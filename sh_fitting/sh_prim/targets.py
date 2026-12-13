"""Fitting targets (our code).

ShapeTarget: the whole shape, as a watertight mesh in SuperFit's frame (fitting box [-1,1]^3),
with ResFit's training point sets:
  - grid nodes of an OPT_RESOLUTION^3 grid, restricted to the dilated target (sdf <= dilation),
  - surface samples with ResFit's curvature weights (for the surface-SDF loss and, jittered,
    for the surface-adjacent occupancy loss).
The point sampling and weights call SuperFit's own functions (imported, not copied):
superfit.optim.curvature.get_points_and_weights / get_curvature_weights_for_points.

PartSet: K target parts of that shape. Every part provides
  member(p) -> [K,N] bool   (region membership; the inside-shape test is separate)
  sdf_grid  -> [K,R,R,R]    part SDF on the centered SF grid (init, center regularizer, part IoU)
Per-part labels (handoff Step C, same rule as tools/partwise_resfit.py's don't-care mode):
  1 = inside the shape and in part k, 0 = outside the shape, -1 = inside another part (ignored).
"""
from dataclasses import dataclass

import cubvh
import numpy as np
import torch as th

from superfit.optim.curvature import get_points_and_weights, get_curvature_weights_for_points

from .grids import centered_grid, sample_grid


@dataclass
class ResFitSampling:
    """ResFit's defaults (superfit/utils/config.py AlgorithmConfig, main setting)."""
    opt_resolution: int = 64          # OPT_RESOLUTION
    dilation: float = 0.15            # TARGET_MODE_DILATION (TARGET_MODE = "dilated")
    n_surface: int = 100_000          # N_SURFACE_POINTS
    adj_perturbation: float = 0.05    # SURFACE_ADJ_PERTURBATION_SCALE: uniform in +-0.025
    use_curvature: bool = True        # USE_CURVATURE_WEIGHTS
    internal_curvature: bool = True   # INTERNAL_CURVATURE_WEIGHTS
    sdf_grid_res: int = 128           # our part-SDF grid (init / regularizer / IoU)


class ShapeTarget:
    def __init__(self, mesh, cfg: ResFitSampling = ResFitSampling(), device="cuda"):
        self.mesh = mesh
        self.cfg = cfg
        self.device = device
        self.bvh = cubvh.cuBVH(mesh.vertices, mesh.faces)
        # training grid (dilated target region)
        g = centered_grid(cfg.opt_resolution, device)
        T = self.sdf(g)
        keep = T <= cfg.dilation
        self.grid_pts = g[keep]
        # surface samples with curvature weights (ResFit)
        sk = _SketcherLike(device)
        P, W, C_vertex = get_points_and_weights(mesh, sk, n_points=cfg.n_surface)
        self.surf_pts, self.surf_w = P.float(), W.float()
        gw = get_curvature_weights_for_points(self.grid_pts, self.bvh, mesh, C_vertex=C_vertex).float()
        if not cfg.use_curvature:
            self.surf_w = th.zeros_like(self.surf_w)
            gw = th.zeros_like(gw)
        if not cfg.internal_curvature:
            gw = th.zeros_like(gw)
        self.grid_w = gw
        # dense SDF on the part-SDF grid
        self.sdf_res = cfg.sdf_grid_res
        self.sdf_grid_pts = centered_grid(self.sdf_res, device)
        self.sdf_grid = self.sdf(self.sdf_grid_pts).reshape((self.sdf_res,) * 3)

    def sdf(self, p, chunk=2_000_000):
        out = []
        for a in range(0, p.shape[0], chunk):
            d, _, _ = self.bvh.signed_distance(p[a:a + chunk].float().contiguous(), return_uvw=False,
                                               mode="watertight")
            out.append(d)
        return th.cat(out)

    def inside(self, p):
        return self.sdf(p) <= 0

    def adjacent_points(self, extra=None):
        """ResFit's surface-adjacent samples: surface points + uniform jitter (+-scale/2).
        `extra` ([M,3] points on the *predicted* surface, ResFit's BIDIR sampling) replaces the
        tail of the target samples."""
        pts = self.surf_pts
        if extra is not None and extra.shape[0] > 0:
            n = pts.shape[0] - extra.shape[0]
            pts = th.cat([pts[:n], extra])
        return pts + (th.rand_like(pts) - 0.5) * self.cfg.adj_perturbation


class _SketcherLike:
    """get_points_and_weights only reads .device and .dtype."""

    def __init__(self, device):
        self.device = th.device(device)
        self.dtype = th.float32


class PartSet:
    """Base: K parts of a ShapeTarget. Subclasses set node_ids, sdf_grid and member()."""
    node_ids: list
    sdf_grid: th.Tensor  # [K,R,R,R], SF frame, centered grid of ShapeTarget.sdf_res

    def __init__(self, shape: ShapeTarget):
        self.shape = shape

    @property
    def K(self):
        return len(self.node_ids)

    def member(self, p):
        raise NotImplementedError

    def labels(self, p, inside=None):
        """[K,N] int8: 1 pos, 0 neg, -1 don't care."""
        if inside is None:
            inside = self.shape.inside(p)
        m = self.member(p)
        lab = th.where(m, th.ones_like(m, dtype=th.int8), -th.ones_like(m, dtype=th.int8))
        return th.where(inside[None], lab, th.zeros_like(lab))

    def part_sdf_at(self, p):
        """[K,N] part SDF (trilinear on sdf_grid); differentiable w.r.t. p. p: [K,N,3] or [N,3]."""
        if p.dim() == 2:
            return sample_grid(self.sdf_grid, p, align_corners=False)
        return th.stack([sample_grid(self.sdf_grid[k], p[k], align_corners=False) for k in range(self.K)])

    def subset(self, idx):
        raise NotImplementedError


class WholeShapePart(PartSet):
    """One part = the whole shape (single-primitive fits, sanity tests)."""

    def __init__(self, shape):
        super().__init__(shape)
        self.node_ids = [0]
        self.sdf_grid = shape.sdf_grid[None]

    def member(self, p):
        return th.ones(1, p.shape[0], dtype=th.bool, device=p.device)


class GridParts(PartSet):
    """Parts given as SF-frame grids: part SDFs [K,R,R,R] (centered grid) and a label grid
    (any integer labels, nearest lookup) with each part's label set, optionally intersected with
    half-spaces n.p <= d (planes [P,4] = (n, d) per part, from geometric splits). Used by the
    PartField adapter and by synthetic multi-part tests."""

    def __init__(self, shape, node_ids, sdf_grid, label_fn, label_sets, planes=None):
        super().__init__(shape)
        self.node_ids = list(node_ids)
        self.sdf_grid = sdf_grid
        self.label_fn = label_fn
        self.label_sets = [th.as_tensor(sorted(s), device=sdf_grid.device) for s in label_sets]
        self.planes = planes if planes is not None else [None] * len(self.node_ids)

    def member(self, p):
        lab = self.label_fn(p)
        out = []
        for s, pl in zip(self.label_sets, self.planes):
            m = th.isin(lab, s)
            if pl is not None and len(pl):
                pl = th.as_tensor(pl, device=p.device, dtype=p.dtype)
                m = m & ((p @ pl[:, :3].T - pl[:, 3]) <= 0).all(1)
            out.append(m)
        return th.stack(out)

    def subset(self, idx):
        return GridParts(self.shape, [self.node_ids[i] for i in idx], self.sdf_grid[list(idx)],
                         self.label_fn, [self.label_sets[i].tolist() for i in idx],
                         [self.planes[i] for i in idx])
