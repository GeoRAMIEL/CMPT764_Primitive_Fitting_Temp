"""Build and sample 3D voxel grids on [-1,1]^3.

Project code, not from SuperFit or PartField. Two grid conventions are used,
differing in where the R samples along each axis sit:

- Centered (SuperFit / geolipi `Sketcher` "centered" mode): cell centers,
  at 2*(i+0.5)/R - 1. Never reaches ±1.
  Build with `centered_grid`; sample with `sample_grid(align_corners=False)`.
- Node (PartField npz grids): cell corners, at -1 + 2*i/(R-1). Includes ±1.
  Sample with `sample_grid(align_corners=True)` or `nearest_grid`.

    e.g. R=4:  centered  -0.75  -0.25   0.25   0.75
               node      -1     -1/3    1/3    1

Both conventions index volumes [i, j, k] = [x, y, z] and flatten points in
ij order (i slowest, k fastest).

Both span [-1,1]^3, but in different coordinate frames: SuperFit and PartField
normalize meshes differently. See `segment_adapter.to_npz` for the conversion.
"""

from typing import Literal
import torch
import torch.nn.functional as F


def centered_grid(res: int, device: torch.device | str = "cuda") -> torch.Tensor:
    """Cell centers of [-1,1]^3 on a res^3 grid (SuperFit "centered" convention).

    Points are flattened in ij order (i slowest, k fastest), so point (i,j,k)
    is at 2*(i+0.5)/res - 1 per axis.
    Sample volumes on this grid with align_corners=False.

    Args:
        res: The desired resolution along each axis of the grid
        device: The device to create the tensor on

    Returns:
        A float32 tensor with shape [res**3, 3]
    """
    axis_coords = (torch.arange(res, device=device, dtype=torch.float32) + 0.5) / res * 2 - 1
    return torch.stack(
        torch.meshgrid(axis_coords, axis_coords, axis_coords, indexing="ij"),
        dim=-1,
    ).reshape(-1, 3)


def sample_grid(
    vol: torch.Tensor,
    points: torch.Tensor,
    align_corners: bool,
    padding_mode: Literal["zeros", "border", "reflection"] = "border"
) -> torch.Tensor:
    """Trilinearly interpolate a voxel volume at arbitrary points.

    Differentiable w.r.t. `points` (and `vol`).

    Args:
        vol: Tensor with shape [R,R,R] scalar volume, or [C,R,R,R] for C channels.
            Indexed [i, j, k] with i along x, j along y, k along z.

        points: Tensor with shape [N,3] xyz points in [-1,1]^3.

        align_corners: Which grid convention `vol` uses (see module docstring).
            False - cell-centered grids (`centered_grid`, SuperFit Sketcher).
            True - node grids (PartField npz).

        padding_mode: How points outside [-1,1]^3 are handled.
            "border" clamps to the nearest edge value.
            Passed to `F.grid_sample`.

    Returns:
        [N] if `vol` is [R,R,R], else [C,N]. Same dtype as `vol`.
    """
    single_channel = vol.dim() == 3
    vol_5d = vol[None, None] if single_channel else vol[None]  # [1, C, R, R, R]

    # grid_sample reads the last dim as (x=W, y=H, z=D), i.e. (k, j, i), so flip xyz.
    sample_coords = points[:, [2, 1, 0]].reshape(1, 1, 1, -1, 3).to(vol_5d.dtype)

    # "bilinear" on a 5D input is trilinear interpolation.
    out = F.grid_sample(
        vol_5d, sample_coords, mode="bilinear",
        padding_mode=padding_mode, align_corners=align_corners,
    )
    out = out.reshape(vol_5d.shape[1], -1)  # [C, N]
    return out[0] if single_channel else out


def nearest_grid(
    volume: torch.Tensor,
    points: torch.Tensor,
    lo: float = -1.0,
    hi: float = 1.0,
) -> torch.Tensor:
    """Look up the value of the nearest grid node at each point.

    Use this instead of `sample_grid` for values that can't be interpolated,
    such as integer part labels. Not differentiable.

    Uses the node-grid convention (align_corners=True, PartField npz): node i
    along each axis is at lo + i * (hi - lo) / (R - 1).

    Args:
        volume: Tensor with shape [R,R,R], indexed [i, j, k] with i along x,
            j along y, k along z.
        points: Tensor with shape [N,3] of xyz points. Points outside
            [lo,hi]^3 snap to the nearest edge node.
        lo: Coordinate of the first node (i = 0) along each axis.
        hi: Coordinate of the last node (i = R-1) along each axis.

    Returns:
        Tensor with shape [N], same dtype as `volume`.
    """
    res = volume.shape[0]

    # Map each coordinate from [lo, hi] to a continuous node index in [0, res-1],
    # then round to the nearest node.
    normalized = (points - lo) / (hi - lo)
    node_idx = torch.round(normalized * (res - 1)).long().clamp(0, res - 1)

    return volume[node_idx[:, 0], node_idx[:, 1], node_idx[:, 2]]
