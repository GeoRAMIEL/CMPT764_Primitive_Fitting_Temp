"""Grid helpers (our code). Two grid conventions are used in this project:

- SuperFit / geolipi `Sketcher` ("centered" mode): R^3 cell centers of [-1,1]^3, ij order,
  point (i,j,k) at (2*(i+0.5)/R - 1, ...). Sampled with align_corners=False.
- PartField npz grids: R^3 nodes lo + i*h with lo=-1, hi=1, ij order. Sampled with align_corners=True.
"""
import torch as th
import torch.nn.functional as F


def centered_grid(res, device="cuda"):
    g = (th.arange(res, device=device, dtype=th.float32) + 0.5) / res * 2 - 1
    return th.stack(th.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)


def sample_grid(vol, p, align_corners, padding_mode="border"):
    """vol: [R,R,R] (or [C,R,R,R]) indexed [i=x, j=y, k=z]; p: [N,3] in [-1,1]^3 -> [N] (or [C,N]).
    Trilinear, differentiable w.r.t. p."""
    squeeze = vol.dim() == 3
    v = vol[None, None] if squeeze else vol[None]
    grid = p[:, [2, 1, 0]].reshape(1, 1, 1, -1, 3).to(v.dtype)  # grid_sample wants (W=k, H=j, D=i)
    out = F.grid_sample(v, grid, mode="bilinear", padding_mode=padding_mode, align_corners=align_corners)
    out = out.reshape(v.shape[1], -1)
    return out[0] if squeeze else out


def nearest_grid(vol, p, lo=-1.0, hi=1.0):
    """Nearest-node lookup on a node grid (align_corners=True convention). vol: [R,R,R]."""
    R = vol.shape[0]
    idx = th.round((p - lo) / (hi - lo) * (R - 1)).long().clamp(0, R - 1)
    return vol[idx[:, 0], idx[:, 1], idx[:, 2]]
