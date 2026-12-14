"""Batched per-part fitting (Step C) and joint refinement of the union (Step E).

The loss follows ResFit's (superfit/optim/fast_opt.py + optim/losses.py, re-implemented here for
our primitive with diffenrences):
  soft occupancy   occ = sigmoid(-tanh(k f) k), k log-annealed 10 -> 15 (SCALE_FACTOR_START/END)
  grid occupancy   2.0 * 0.5 * mean_mask (occ - target)^2 (1 + curvature weight)   (LOSS_OCC_ALPHA)
  surface-adjacent 2.0 * same on jittered surface samples, renewed every 100 its   (LOSS_SURFACE_ADJ_OCC_ALPHA)
                   with 25% of them drawn on the predicted surface (BIDIR, ratio 0.75)
  surface SDF      1.0 * 0.5 * mean f(surface)^2 (1 + curvature weight)            (LOSS_SURFACE_SDF_ALPHA)
  Adam, lr 0.01; best iterate kept (ResFit keeps the best by grid / surface-adjacent IoU).
Left out on purpose: ResFit's parsimony terms (existence logits, primitive-count, overlap and
un-overlap losses), its surface-adjacent SDF term (our f is not Euclidean away from the surface),
and stochastic preconditioning.

Differences with superfit:
  * per-part masked targets: label 1 inside part k, 0 outside the shape, -1 (ignored) inside other
    parts; the K primitives are fitted in one batch, each against its own labels.
  * loss band. ResFit only counts points with predicted sdf <= LOSS_BAND (0.05), in all three terms
    (grid occupancy, surface-adjacent occupancy and surface SDF). It can afford that because
    MSD-initialized primitives already cover the target; one ellipsoid per part cannot grow into
    target regions it does not yet reach. Ours:
      - occupancy terms: band applied, but with `band_keep_positive` (default) positive points are
        always counted;
      - surface SDF term: no band at all. In parts mode the ownership mask (part k's own surface
        samples) already excludes other parts' surfaces, and far own samples should pull the
        primitive outward. Since f^2 is unbounded, those far samples give the largest gradients
        early on. In union mode every sample pulls its nearest primitive (by f), even one from a
        different part, where ResFit would ignore samples more than 0.05 outside the union.
  * regularizers: SH smoothness sum [l(l+1)]^p c_lm^2 and a center-inside-part penalty relu(sdf_part(t)).
  * degree schedule: affine frame first, then SH degrees unlocked one at a time.
"""
import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from .sh_primitive import SHPrimitives

# Vertex count of the per-primitive meshes that `sample_pred_surface` samples (1280 faces).
# 642 = 10 * 4^3 + 2, the icosphere count after 3 subdivisions; any count works with our Fibonacci
# triangulation. Coarser than EXPORT_SPHERE_VERTICES on purpose: it runs at every resample, and its chord
# error (~0.3% of the radius) is far below the +-0.025 jitter of the surface-adjacent points.
PRED_SURFACE_SPHERE_VERTICES = 642


@dataclass
class FitConfig:
    """hyperparameters for the fitting stages"""
    L: int = 3
    stage_degrees: tuple = (1, 2, 3)          # active SH degree per stage; 1 = affine frame only
    stage_iters: tuple = (250, 250, 250)
    lr: float = 0.01                          # learning rate for Adam
    occ_sharpness_start: float = 10.0         # controls how sharp the soft occupancy function is
    occ_sharpness_end: float = 15.0           # controls how sharp the soft occupancy function is
    w_occ: float = 2.0                        # weight of the grid occupancy loss (LOSS_OCC_ALPHA)
    w_adj_occ: float = 2.0                    # weight of the surface-adjacent occupancy loss (LOSS_SURFACE_ADJ_OCC_ALPHA)
    w_surf_sdf: float = 1.0                   # weight of the surface SDF loss (LOSS_SURFACE_SDF_ALPHA)
    loss_band: float = 0.05                   # LOSS_BAND; None = no band mask
    band_keep_positive: bool = True
    lambda_smooth: float = 1e-4
    smooth_power: float = 1.0
    lambda_center: float = 10.0
    surf_adj_pts_resample_freq: int = 100     # how often (in optimization iterations) to resample the surface-adjacent points
    bidir_keep: float = 0.75                  # BIDIR_SAMPLE_RATIO (fraction of target samples kept)
    eval_every: int = 10
    log_every: int = 100
    verbose: bool = True

    def schedule(self):
        """Return the active SH degree per iteration, according to the stage degrees and iterations."""
        out = []
        for deg, n in zip(self.stage_degrees, self.stage_iters):
            out += [min(deg, self.L)] * n
        return out


def fixed_degree_config(L, iters_per_stage=250, **kw):
    """Affine stage, then one stage per SH degree 2..L."""
    degs = tuple([1] + list(range(2, L + 1)))
    return FitConfig(L=L, stage_degrees=degs, stage_iters=(iters_per_stage,) * len(degs), **kw)


def _occ_loss(f, labels, w, k, cfg):
    """Masked ResFit occupancy MSE per primitive. f, labels: [K,N]; w: [N] -> [K]."""
    occ = SHPrimitives.occupancy_from_sdf(f, k)
    target = (labels == 1).float()
    mask = labels >= 0
    if cfg.loss_band is not None:
        band = f.detach() <= cfg.loss_band
        if cfg.band_keep_positive:
            band = band | (labels == 1)
        mask = mask & band
    mask = mask.float()
    return 0.5 * (mask * (occ - target) ** 2 * (1 + w[None])).sum(1) / (mask.sum(1) + 1e-8)


def _surf_loss(f, surf_in_part, w):
    """Masked and Weighted MSE of 1/2 f^2; pushes surface point f towards 0. f: [K,N], surf_in_part: [K,N] bool, w: [N]."""
    mask = surf_in_part.float()
    return 0.5 * (mask * f ** 2 * (1 + w[None])).sum(1) / (mask.sum(1) + 1e-8)


def _smooth_reg(prims, power=1.0):
    """For p=1, measures how steeply log r changes from direction to direction (Dirichlet energy)"""
    deg = prims.coeff_degree.float()
    return ((deg * (deg + 1)) ** power * prims.active_sh_coeffs() ** 2).sum(1)


def _hard_iou(f, labels):
    """[K,N] sdf and labels -> [K] IoU over cared points."""
    care = labels >= 0
    pred = (f <= 0) & care
    tgt = labels == 1
    inter = (pred & tgt).sum(1).float()
    union = (pred | tgt).sum(1).float()
    return inter / union.clamp_min(1)


def sample_pred_surface(prims, n):
    """n points on the union of the primitives' explicit surfaces 
    (area-weighted over all primitives -> larger primitives get more points)."""
    vertices, faces = prims.explicit_vertices(PRED_SURFACE_SPHERE_VERTICES)
    tri = vertices[:, faces]  # [K,F,3,3]
    area = 0.5 * torch.linalg.norm(torch.cross(tri[..., 1, :] - tri[..., 0, :], tri[..., 2, :] - tri[..., 0, :], dim=-1), dim=-1)
    area = area.reshape(-1)
    idx = torch.multinomial(area / area.sum(), n, replacement=True)
    tri = tri.reshape(-1, 3, 3)[idx]
    u = torch.rand(n, 2, device=vertices.device)
    flip = u.sum(1) > 1
    u[flip] = 1 - u[flip]
    return tri[:, 0] + u[:, :1] * (tri[:, 1] - tri[:, 0]) + u[:, 1:] * (tri[:, 2] - tri[:, 0])


class _Best:
    """Keeps the best iterate per primitive (by IoU on the training grid)."""

    def __init__(self, prims):
        self.iou = torch.full((prims.n_prims,), -1.0, device=prims.center.device)
        self.state = {n: p.detach().clone() for n, p in prims.named_parameters()}
        self.degree = torch.full((prims.n_prims,), prims.active_degree, device=prims.center.device)

    def update(self, prims, iou):
        better = iou > self.iou + 1e-6
        if better.any():
            self.iou = torch.where(better, iou, self.iou)
            for n, p in prims.named_parameters():
                self.state[n][better] = p.detach()[better]
            if "sh_coeffs" in self.state:  # store masked coefficients so degree is part of the state
                self.state["sh_coeffs"][better] = prims.active_sh_coeffs().detach()[better]
            self.degree[better] = prims.active_degree

    def load_into_prims(self, prims):
        with torch.no_grad():
            for n, p in prims.named_parameters():
                p.copy_(self.state[n])
        prims.active_degree = prims.max_degree
        return self.degree


def fit_parts(prims, parts, cfg: FitConfig, mode="parts"):
    """Optimize `prims` (K primitives) against `parts` (K part targets, row k <-> primitive k).
    mode="parts": each primitive against its own masked labels (Step C).
    mode="union": the hard-min union against the whole shape, no part masks (Step E); the loss
                  band still applies to the occupancy terms. The parts are only used for the
                  center-inside-part regularizer.
    Returns (prims, info)."""
    shape = parts.shape
    dev = prims.center.device
    # schedule length = total iteration count, each element is the active SH degree for that iteration
    # (incremental, e.g., [1,1,1,2,2,3,3,...] for L=3)
    schedule = cfg.schedule()
    n_it = len(schedule)
    occ_sharpnesses = np.exp(np.linspace(math.log(cfg.occ_sharpness_start), math.log(cfg.occ_sharpness_end), n_it))
    union = mode == "union"

    grid_pts, grid_pt_weights = shape.grid_pts, shape.grid_w
    surf_pts, surf_pt_weights = shape.surf_pts, shape.surf_w
    grid_inside = shape.inside(grid_pts) # [N] bool for the grid points; used for the occupancy loss and IoU evaluation
    if union:
        grid_labels = grid_inside.to(torch.int8)[None] # for the whole shape, all primitives share the same labels (1 inside, 0 outside)
        surf_in_part = torch.ones(1, surf_pts.shape[0], dtype=torch.bool, device=dev)
    else:
        grid_labels = parts.labels(grid_pts, grid_inside) # [K,N] int8: 1 pos, 0 neg, -1 don't care; each primitive has its own labels (K parts, N points each)
        surf_in_part = parts.member(surf_pts)

    # One Adam for all degree stages. Masked SH coefficients get zero gradients and stay at 0, but
    # Adam's step counter is per tensor (all degrees share `prims.sh_coeffs`), so it keeps counting while they
    # are masked. When a degree is unlocked, its coefficients have m = v = 0 but are bias-corrected
    # with the large shared step count; v-hat is then too small and their first few dozen updates are
    # ~3-5x lr (more for later degrees). Kept as is: all reported results use this behaviour.
    # Resetting optimizer.state[prims.sh_coeffs] at each degree change would give them normal lr-sized steps.
    optimizer = torch.optim.Adam(prims.parameters(), lr=cfg.lr)

    @torch.no_grad()
    def grid_iou():
        """Hard IoU on the training grid, [K]: per primitive in parts mode; in union mode the union's
        single score repeated K times, so _Best keeps or rejects all primitives together (they
        interact, so a snapshot mixing iterations would be a union that was never evaluated)."""
        f_eval = prims.ray_sdf(grid_pts)
        if union:
            f_eval = f_eval.min(0, keepdim=True).values
        iou = _hard_iou(f_eval, grid_labels)
        return iou.expand(prims.n_prims) if union else iou

    # The input state is a candidate too (the in-loop evaluation runs after the step): otherwise a
    # refinement that never improves would return its first iterate instead of the Step-C input.
    best = _Best(prims)
    prims.active_degree = schedule[0]
    best.update(prims, grid_iou())
    eval_history = []
    t0 = time.time()
    adj_pts = None
    adj_labels = None
    for it in range(n_it):
        prims.active_degree = schedule[it]
        occ_sharpness = float(occ_sharpnesses[it])
        # resample the surface-adjacent points every `surf_adj_pts_resample_freq` iterations
        if it % cfg.surf_adj_pts_resample_freq == 0:
            with torch.no_grad():
                n_extra = int(round((1 - cfg.bidir_keep) * surf_pts.shape[0])) if it > 0 else 0
                extra = sample_pred_surface(prims, n_extra) if n_extra > 0 else None
                adj_pts = shape.adjacent_points(extra)
                adj_inside = shape.inside(adj_pts)
                if union:
                    adj_labels = adj_inside.to(torch.int8)[None]
                else:
                    adj_labels = parts.labels(adj_pts, adj_inside)

        # "forward pass": compute radial SDF values of the primitives on the grid, surface-adjacent, and surface points (all [K,N])
        f_grid = prims.ray_sdf(grid_pts)
        f_adj = prims.ray_sdf(adj_pts)
        f_surf = prims.ray_sdf(surf_pts)
        if union:
            # the union of the K primitives is used for the loss, so we take the hard-min over all K primitives
            f_grid, f_adj, f_surf = (x.min(0, keepdim=True).values for x in (f_grid, f_adj, f_surf))

        # occupancy losses: grid, surface-adjacent, and surface SDF
        l_occ = _occ_loss(f_grid, grid_labels, grid_pt_weights, occ_sharpness, cfg)
        l_adj = _occ_loss(f_adj, adj_labels, surf_pt_weights, occ_sharpness, cfg)
        l_surf = _surf_loss(f_surf, surf_in_part, surf_pt_weights)
        # Each term is a per-part mean ([K])
        # not weighting parts by their size or pt count -> keeps lambda_smooth / lambda_center equally strong for every part.
        # In union mode K = 1 after the min
        loss = (cfg.w_occ * l_occ + cfg.w_adj_occ * l_adj + cfg.w_surf_sdf * l_surf).sum()
        # regularizer 1: SH smoothness sum [l(l+1)]^p c_lm^2
        reg_smooth = _smooth_reg(prims, cfg.smooth_power).sum()
        # regularizer 2: center must stay inside its own part (star-shape assumption), in both modes
        reg_center = torch.relu(parts.part_sdf_at(prims.center[:, None])[:, 0]).sum()
        total = loss + cfg.lambda_smooth * reg_smooth + cfg.lambda_center * reg_center

        # backward pass and optimization step
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        optimizer.step()

        # evaluation and logging
        if it % cfg.eval_every == 0 or it == n_it - 1:
            iou = grid_iou()
            best.update(prims, iou)
            eval_history.append(dict(it=it, degree=schedule[it], occ_sharpness=occ_sharpness, loss=float(loss), iou=iou.tolist()))
            if cfg.verbose and (it % cfg.log_every == 0 or it == n_it - 1):
                print(f"  [{mode}] it {it:4d} deg {schedule[it]} occ_sharpness {occ_sharpness:5.2f} loss {float(loss):.5f} "
                      f"reg_smooth {float(reg_smooth):.3f} reg_center {float(reg_center):.4f} "
                      f"IoU mean {float(iou.mean()):.4f} min {float(iou.min()):.4f} ({time.time() - t0:.1f}s)",
                      flush=True)
    # optimization done; load the best iterate into `prims` and return info
    best_degree = best.load_into_prims(prims)
    info = dict(train_iou=best.iou.tolist(), best_degree=best_degree.tolist(), history=eval_history,
                time_s=time.time() - t0, iters=n_it)
    return prims, info
