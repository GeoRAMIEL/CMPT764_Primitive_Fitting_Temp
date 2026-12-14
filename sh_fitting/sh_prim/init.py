"""Initialization of one SH primitive per part (handoff Step B; our code).

center t : the centroid of the part's interior points if it is deep inside the part (part SDF there
           <= `centroid_depth` x the deepest value), since the PCA ellipsoid is centred on it;
           otherwise the most interior grid point (min part SDF), a medial-axis-like point that,
           unlike the centroid, cannot lie outside a curved part.
frame    : PCA of the part's interior points. A solid ellipsoid with semi-axis a has variance a^2/5
           along it, so s_k = sqrt(5 lambda_k); R = eigenvectors with det +1.
SH coeffs: 0, so the primitive starts as exactly that ellipsoid.
"""
import torch as th

from .sh_primitive import SHPrimitives


def init_from_parts(parts, L=3, min_scale=0.01, centroid_depth=0.5):
    grid = parts.shape.sdf_grid_pts
    ts, Rs, ss = [], [], []
    for k in range(parts.K):
        sdf = parts.sdf_grid[k].reshape(-1)
        inside = sdf <= 0
        if inside.sum() < 4:  # degenerate part: fall back to the few nearest grid points
            inside = sdf <= th.topk(sdf, 8, largest=False).values.max()
        pts = grid[inside]
        mu = pts.mean(0)
        sdf_mu = parts.part_sdf_at(mu[None])[k, 0]
        t = mu if sdf_mu <= centroid_depth * sdf.min() else grid[th.argmin(sdf)]
        cov = (pts - mu).T @ (pts - mu) / pts.shape[0]
        lam, V = th.linalg.eigh(cov)
        if th.det(V) < 0:
            V[:, 0] = -V[:, 0]
        s = th.sqrt(5 * lam.clamp_min(0)).clamp_min(min_scale)
        ts.append(t)
        Rs.append(V)
        ss.append(s)
    return SHPrimitives(th.stack(ts), th.stack(Rs), th.stack(ss), max_degree=L)


def random_init(parts, L=3, scale=0.05, seed=0):
    """Ablation: center at a random interior point of the part, random rotation, small isotropic
    scale (no PCA, no medial point)."""
    from .sh_primitive import rot6d_to_matrix
    g = th.Generator(device="cpu").manual_seed(seed)
    grid = parts.shape.sdf_grid_pts
    ts = []
    for k in range(parts.K):
        idx = th.nonzero(parts.sdf_grid[k].reshape(-1) <= 0).squeeze(1)
        if idx.numel() == 0:
            idx = th.argmin(parts.sdf_grid[k].reshape(-1))[None]
        ts.append(grid[idx[th.randint(idx.numel(), (1,), generator=g).item()]])
    R = rot6d_to_matrix(th.randn(parts.K, 6, generator=g)).to(grid.device)
    s = th.full((parts.K, 3), scale, device=grid.device)
    return SHPrimitives(th.stack(ts), R, s, max_degree=L)
