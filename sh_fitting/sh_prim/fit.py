"""Batched per-part fitting (handoff Step C) and joint refinement of the union (Step E). Our code.

The loss follows ResFit's (superfit/optim/fast_opt.py + optim/losses.py, re-implemented here for
our primitive; not copied):
  soft occupancy   occ = sigmoid(-tanh(k f) k), k log-annealed 10 -> 15 (SCALE_FACTOR_START/END)
  grid occupancy   2.0 * 0.5 * mean_mask (occ - target)^2 (1 + curvature weight)   (LOSS_OCC_ALPHA)
  surface-adjacent 2.0 * same on jittered surface samples, renewed every 100 its   (LOSS_SURFACE_ADJ_OCC_ALPHA)
                   with 25% of them drawn on the predicted surface (BIDIR, ratio 0.75)
  surface SDF      1.0 * 0.5 * mean f(surface)^2 (1 + curvature weight)            (LOSS_SURFACE_SDF_ALPHA)
  Adam, lr 0.01; best iterate kept (ResFit keeps the best by grid / surface-adjacent IoU).
Left out on purpose: ResFit's parsimony terms (existence logits, primitive-count, overlap and
un-overlap losses), its surface-adjacent SDF term (our f is not Euclidean away from the surface),
and stochastic preconditioning.

Differences, all ours:
  * per-part masked targets: label 1 inside part k, 0 outside the shape, -1 (ignored) inside other
    parts; the K primitives are fitted in one batch, each against its own labels.
  * ResFit only counts points with predicted sdf <= LOSS_BAND (0.05). It can afford that because
    MSD-initialized primitives already cover the target; one ellipsoid per part cannot grow into
    target regions it does not yet reach. With `band_keep_positive` (default) positive points are
    always counted.
  * regularizers: SH smoothness sum [l(l+1)]^p c_lm^2 and a center-inside-part penalty relu(sdf_part(t)).
  * degree schedule: affine frame first, then SH degrees unlocked one at a time.
"""
import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch as th
import trimesh

from .sh_primitive import SHPrimitives


@dataclass
class FitConfig:
    L: int = 3
    stage_degrees: tuple = (1, 2, 3)          # active SH degree per stage; 1 = affine frame only
    stage_iters: tuple = (250, 250, 250)
    lr: float = 0.01                          # OPT_LR_RATE
    k_start: float = 10.0                     # SCALE_FACTOR_START
    k_end: float = 15.0                       # SCALE_FACTOR_END
    w_occ: float = 2.0
    w_adj_occ: float = 2.0
    w_surf_sdf: float = 1.0
    loss_band: float = 0.05                   # LOSS_BAND; None = no band mask
    band_keep_positive: bool = True
    lambda_smooth: float = 1e-4
    smooth_p: float = 1.0
    lambda_center: float = 10.0
    renew_every: int = 100                    # RENEW_PTS_ITER
    bidir_keep: float = 0.75                  # BIDIR_SAMPLE_RATIO (fraction of target samples kept)
    eval_every: int = 10
    log_every: int = 100
    verbose: bool = True

    def schedule(self):
        out = []
        for deg, n in zip(self.stage_degrees, self.stage_iters):
            out += [min(deg, self.L)] * n
        return out


def fixed_degree_config(L, iters_per_stage=250, **kw):
    """Affine stage, then one stage per SH degree 2..L."""
    degs = tuple([1] + list(range(2, L + 1)))
    return FitConfig(L=L, stage_degrees=degs, stage_iters=(iters_per_stage,) * len(degs), **kw)


def _occ_loss(f, lab, w, k, cfg):
    """Masked ResFit occupancy MSE per primitive. f, lab: [K,N]; w: [N] -> [K]."""
    occ = SHPrimitives.occupancy_from_sdf(f, k)
    tgt = (lab == 1).float()
    m = lab >= 0
    if cfg.loss_band is not None:
        band = f.detach() <= cfg.loss_band
        if cfg.band_keep_positive:
            band = band | (lab == 1)
        m = m & band
    m = m.float()
    return 0.5 * (m * (occ - tgt) ** 2 * (1 + w[None])).sum(1) / (m.sum(1) + 1e-8)


def _surf_loss(f, owner, w):
    m = owner.float()
    return 0.5 * (m * f ** 2 * (1 + w[None])).sum(1) / (m.sum(1) + 1e-8)


def _smooth_reg(prims, p):
    deg = prims.deg.float()
    return ((deg * (deg + 1)) ** p * prims.coeffs() ** 2).sum(1)


def _hard_iou(f, lab):
    """[K,N] sdf and labels -> [K] IoU over cared points."""
    care = lab >= 0
    pred = (f <= 0) & care
    tgt = lab == 1
    inter = (pred & tgt).sum(1).float()
    union = (pred | tgt).sum(1).float()
    return inter / union.clamp_min(1)


def sample_pred_surface(prims, n):
    """n points on the union of the primitives' explicit surfaces (area-weighted)."""
    v, faces = prims.explicit_vertices(642)
    tri = v[:, faces]  # [K,F,3,3]
    area = 0.5 * th.linalg.norm(th.cross(tri[..., 1, :] - tri[..., 0, :], tri[..., 2, :] - tri[..., 0, :], dim=-1), dim=-1)
    area = area.reshape(-1)
    idx = th.multinomial(area / area.sum(), n, replacement=True)
    tri = tri.reshape(-1, 3, 3)[idx]
    u = th.rand(n, 2, device=v.device)
    flip = u.sum(1) > 1
    u[flip] = 1 - u[flip]
    return tri[:, 0] + u[:, :1] * (tri[:, 1] - tri[:, 0]) + u[:, 1:] * (tri[:, 2] - tri[:, 0])


class _Best:
    """Keeps the best iterate per primitive (by IoU on the training grid)."""

    def __init__(self, prims):
        self.iou = th.full((prims.K,), -1.0, device=prims.t.device)
        self.state = {n: p.detach().clone() for n, p in prims.named_parameters()}
        self.degree = th.full((prims.K,), prims.active_degree, device=prims.t.device)

    def update(self, prims, iou):
        better = iou > self.iou + 1e-6
        if better.any():
            self.iou = th.where(better, iou, self.iou)
            for n, p in prims.named_parameters():
                self.state[n][better] = p.detach()[better]
            if "c" in self.state:  # store masked coefficients so degree is part of the state
                self.state["c"][better] = prims.coeffs().detach()[better]
            self.degree[better] = prims.active_degree

    def load(self, prims):
        with th.no_grad():
            for n, p in prims.named_parameters():
                p.copy_(self.state[n])
        prims.active_degree = prims.L
        return self.degree


def fit_parts(prims, parts, cfg: FitConfig, mode="parts"):
    """Optimize `prims` (K primitives) against `parts` (K part targets, row k <-> primitive k).
    mode="parts": each primitive against its own masked labels (Step C).
    mode="union": the hard-min union against the whole shape, no masks (Step E); the parts are
                  only used for the center-inside-part regularizer.
    Returns (prims, info)."""
    shape = parts.shape
    dev = prims.t.device
    sched = cfg.schedule()
    n_it = len(sched)
    ks = np.exp(np.linspace(math.log(cfg.k_start), math.log(cfg.k_end), n_it))
    union = mode == "union"

    grid, grid_w = shape.grid_pts, shape.grid_w
    surf, surf_w = shape.surf_pts, shape.surf_w
    grid_inside = shape.inside(grid)
    if union:
        grid_lab = grid_inside.to(th.int8)[None]
        owner = th.ones(1, surf.shape[0], dtype=th.bool, device=dev)
    else:
        grid_lab = parts.labels(grid, grid_inside)
        owner = parts.member(surf)

    opt = th.optim.Adam(prims.parameters(), lr=cfg.lr)
    best = _Best(prims)
    hist = []
    t0 = time.time()
    adj = adj_lab = None
    for it in range(n_it):
        prims.active_degree = sched[it]
        k = float(ks[it])
        if it % cfg.renew_every == 0:
            with th.no_grad():
                n_extra = int(round((1 - cfg.bidir_keep) * surf.shape[0])) if it > 0 else 0
                extra = sample_pred_surface(prims, n_extra) if n_extra > 0 else None
                adj = shape.adjacent_points(extra)
                adj_inside = shape.inside(adj)
                adj_lab = adj_inside.to(th.int8)[None] if union else parts.labels(adj, adj_inside)

        f_grid = prims.ray_sdf(grid)
        f_adj = prims.ray_sdf(adj)
        f_surf = prims.ray_sdf(surf)
        if union:
            f_grid, f_adj, f_surf = (x.min(0, keepdim=True).values for x in (f_grid, f_adj, f_surf))

        l_occ = _occ_loss(f_grid, grid_lab, grid_w, k, cfg)
        l_adj = _occ_loss(f_adj, adj_lab, surf_w, k, cfg)
        l_surf = _surf_loss(f_surf, owner, surf_w)
        loss = (cfg.w_occ * l_occ + cfg.w_adj_occ * l_adj + cfg.w_surf_sdf * l_surf).sum()
        reg_s = _smooth_reg(prims, cfg.smooth_p).sum()
        # center must stay inside its own part (star-shape assumption), in both modes
        reg_c = th.relu(parts.part_sdf_at(prims.t[:, None])[:, 0]).sum()
        total = loss + cfg.lambda_smooth * reg_s + cfg.lambda_center * reg_c

        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()

        if it % cfg.eval_every == 0 or it == n_it - 1:
            with th.no_grad():
                f_eval = prims.ray_sdf(grid)
                if union:
                    f_eval = f_eval.min(0, keepdim=True).values
                iou = _hard_iou(f_eval, grid_lab)
                if union:  # one score for all primitives
                    iou = iou.expand(prims.K)
                best.update(prims, iou)
                hist.append(dict(it=it, degree=sched[it], k=k, loss=float(loss), iou=iou.tolist()))
            if cfg.verbose and (it % cfg.log_every == 0 or it == n_it - 1):
                print(f"  [{mode}] it {it:4d} deg {sched[it]} k {k:5.2f} loss {float(loss):.5f} "
                      f"reg_s {float(reg_s):.3f} reg_c {float(reg_c):.4f} "
                      f"IoU mean {float(iou.mean()):.4f} min {float(iou.min()):.4f} ({time.time() - t0:.1f}s)",
                      flush=True)
    best_degree = best.load(prims)
    info = dict(train_iou=best.iou.tolist(), best_degree=best_degree.tolist(), history=hist,
                time_s=time.time() - t0, iters=n_it)
    return prims, info
