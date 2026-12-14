"""Fitting targets: the shape to fit, and its division into parts.

ResFitSampling: sampling settings, defaulting to ResFit's (SuperFit's AlgorithmConfig).

ShapeTarget: the whole shape, a watertight mesh in SuperFit's [-1, 1]^3 frame, with ResFit's
    training point sets (dilated-target grid nodes, curvature-weighted surface samples and
    jittered surface-adjacent samples) and a dense SDF grid. Sampling and curvature weights
    call SuperFit's own functions (superfit/optim/curvature.py).

PartSet: K parts of a ShapeTarget, matched to K primitives by index. It provides per-part
    membership, training labels and part SDFs.
    Subclasses:
        WholeShapePart: the whole shape as one part (single-primitive fits, sanity tests).
        GridParts: parts from a label grid, optionally cut by half-spaces (PartField adapter
            and geometric splits).

Per-part labels (docs/sh_primitive_idea_handoff.md, "Step C"):
     1  in part k
     0  outside the shape
    -1  in another part (ignored by the losses)
"""

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Self
import cubvh
from numpy.typing import ArrayLike
import torch
import trimesh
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
    """The whole target shape: a watertight mesh in SuperFit's [-1, 1]^3 frame, with ResFit's
    training point sets and a dense SDF grid.

    Attributes:
        mesh: The target mesh.
        cfg: Sampling settings.
        device: Device of every tensor attribute.
        bvh: cubvh BVH of the mesh, for distance queries.
        grid_pts: [G,3] nodes of the opt_resolution^3 grid within cfg.dilation of the shape.
        grid_w: [G] curvature weights of grid_pts.
        surf_pts: [S,3] surface samples.
        surf_w: [S] curvature weights of surf_pts.
        sdf_res: Resolution R of the dense SDF grid.
        sdf_grid_pts: [R^3,3] centered-grid points.
        sdf_grid: [R,R,R] the shape's SDF at sdf_grid_pts.

    The fitting losses scale by (1 + w), so a curvature weight of 0 means unweighted.
    """

    def __init__(
        self,
        mesh: trimesh.Trimesh,
        cfg: ResFitSampling | None = None,
        device: torch.device | str = "cuda",
    ):
        """
        Args:
            mesh: Watertight target mesh in SuperFit's [-1, 1]^3 frame.
            cfg: Sampling settings; ResFit's defaults if None.
            device: Device for all point sets and grids.
        """
        self.mesh = mesh
        self.cfg = cfg if cfg is not None else ResFitSampling()
        self.device = device
        self.bvh = cubvh.cuBVH(mesh.vertices, mesh.faces)

        # ResFit's dilated target: nodes of the opt_resolution^3 grid with sdf <= dilation.
        grid = centered_grid(self.cfg.opt_resolution, self.device)
        self.grid_pts = grid[self.sdf(grid) <= self.cfg.dilation]

        # Surface samples, and curvature weights for them and for grid_pts (SuperFit's functions).
        sketcher = SimpleNamespace(device=torch.device(self.device), dtype=torch.float32)
        surf_pts, surf_w, vertex_curvature = get_points_and_weights(self.mesh, sketcher, n_points=self.cfg.n_surface)
        surf_w = surf_w.float()
        grid_w = get_curvature_weights_for_points(self.grid_pts, self.bvh, self.mesh, C_vertex=vertex_curvature).float()
        use_surf_w = self.cfg.use_curvature
        use_grid_w = self.cfg.use_curvature and self.cfg.internal_curvature
        self.surf_pts = surf_pts.float()
        self.surf_w = surf_w if use_surf_w else torch.zeros_like(surf_w)
        self.grid_w = grid_w if use_grid_w else torch.zeros_like(grid_w)

        # The shape's SDF on the centered sdf_grid_res^3 grid (part IoU, init, center regularizer)
        self.sdf_res = self.cfg.sdf_grid_res
        self.sdf_grid_pts = centered_grid(self.sdf_res, self.device)
        self.sdf_grid = self.sdf(self.sdf_grid_pts).reshape((self.sdf_res,) * 3)

    def sdf(self, points: torch.Tensor, chunk: int = 2_000_000) -> torch.Tensor:
        """Signed distance of each point to the mesh. Negative points are inside.

        Args:
            points: A tensor with shape [N, 3]
            chunk: Points per BVH query (to bound GPU memory)

        Returns:
            A float32 tensor with shape [N] containing signed distance to the mesh.
        """
        distances = torch.empty(points.shape[0], dtype=torch.float32, device=self.device)
        for start in range(0, points.shape[0], chunk):
            end = start + chunk
            distance, _, _ = self.bvh.signed_distance(points[start:end], return_uvw=False, mode="watertight")
            distances[start:end] = distance
        return distances

    def inside(self, points: torch.Tensor) -> torch.Tensor:
        """Returns a bool tensor with shape [N] where the point is inside the shape (sdf <= 0)"""
        return self.sdf(points) <= 0

    def adjacent_points(self, extra: torch.Tensor | None = None) -> torch.Tensor:
        """ResFit's surface-adjacent samples: surface points plus uniform jitter.

        Each coordinate gets independent noise in [-a/2, a/2], a = cfg.adj_perturbation
        (±0.025 by default). New jitter is drawn on every call.

        Args:
            extra: Optional [M,3] points on the predicted surface (ResFit's bidirectional
                sampling), on the same device as surf_pts. They replace the last M surface
                samples, so the result stays index-aligned with surf_w.

        Returns:
            Tensor with shape [S,3] jittered points: the first S - M surface samples, then `extra`.
        """
        points = self.surf_pts
        if extra is not None and extra.shape[0] > 0:
            n_keep = points.shape[0] - extra.shape[0]
            assert n_keep >= 0, f"{extra.shape[0]} extra points but only {points.shape[0]} surface samples"
            points = torch.cat([points[:n_keep], extra])
        jitter = (torch.rand_like(points) - 0.5) * self.cfg.adj_perturbation
        return points + jitter


class PartSet(ABC):
    """Abstract Base Class: K parts of a ShapeTarget.

    Part k is matched with to primitive k by index.

    Attributes:
        node_ids: A list containing the integer ids for each Part.
        sdf_grid: [K,R,R,R] part SDFs on ShapeTarget's centered grid,
            in SuperFit's [-1, 1]^3 frame.
        shape: The ShapeTarget object these parts divide.
    """
    node_ids: list[int]
    sdf_grid: torch.Tensor

    def __init__(self, shape: ShapeTarget):
        self.shape = shape

    @property
    def K(self) -> int:
        """Number of parts."""
        return len(self.node_ids)

    @abstractmethod
    def member(self, points: torch.Tensor) -> torch.Tensor:
        """Determines whether each point lies in part k's region.

        Region membership only; whether the point is inside the shape is tested separately.

        Args:
            points: [N,3] query points.

        Returns:
            A bool tensor with shape [K, N].
        """

    def labels(self, points: torch.Tensor, inside: torch.Tensor | None = None) -> torch.Tensor:
        """Per-part training labels.

        1 = in part k, 0 = outside the shape, -1 = in another part (ignored by the losses).

        Args:
            points: [N,3] query points.
            inside: Optional precomputed [N] inside-shape mask, to skip the BVH query.

        Returns:
            An int8 tensor with shape [K,N] containing the labels mentioned above.
        """
        if inside is None:
            inside = self.shape.inside(points)
        labels = torch.full((self.K, points.shape[0]), -1, dtype=torch.int8, device=points.device)
        labels[self.member(points)] = 1
        labels[:, ~inside] = 0
        return labels

    def part_sdf_at(self, points: torch.Tensor) -> torch.Tensor:
        """Part SDFs sampled trilinearly from sdf_grid; differentiable w.r.t. points.

        Args:
            points: Either [N,3], where every part's SDF is sampled at the same points, or
                [K,N,3], where part k's SDF is sampled at its own points points[k].

        Returns:
            A float tensor with shape [K,N].
        """
        if points.dim() == 2:
            return sample_grid(self.sdf_grid, points, align_corners=False)
        return torch.stack([
            sample_grid(self.sdf_grid[k], points[k], align_corners=False) for k in range(self.K)
        ])

    @abstractmethod
    def subset(self, idx: list[int]) -> Self:
        """Get the Parts at indices `idx`, in that order.

        Args:
            idx: A list containing the indices of specific Parts.

        Returns:
            A PartSet object containing the specific Parts.
        """


class WholeShapePart(PartSet):
    """The whole shape as a single part, for single-primitive fits and sanity tests."""

    def __init__(self, shape: ShapeTarget):
        super().__init__(shape)
        self.node_ids = [0]     # no segmentation tree: placeholder id
        self.sdf_grid = shape.sdf_grid[None]

    def member(self, points: torch.Tensor) -> torch.Tensor:
        """Every point belongs to the single part.

        Whether a point is inside the shape is handled by labels(), not here.

        Args:
            points: [N,3] query points.

        Returns:
            A bool tensor with shape [1, N].
        """
        return torch.ones(1, points.shape[0], dtype=torch.bool, device=points.device)

    def subset(self, idx: list[int]) -> Self:
        """A new WholeShapePart for the same shape.

        Args:
            idx: [0] is the only valid selection.

        Returns:
            A PartSet object containing the whole Part.

        Raises:
            IndexError: If idx is anything other than [0].
        """
        if list(idx) != [0]:
            raise IndexError(f"WholeShapePart has one part (index 0); got {idx}")
        return type(self)(self.shape)


class GridParts(PartSet):
    """Parts defined by a label grid, optionally cut by half-spaces.

    Point p is in part k if label_fn(p) is in label_sets[k] and n·p <= d for every row
    (n, d) of planes[k]. Used by the PartField adapter and geometric splits.

    Attributes:
        shape: The ShapeTarget these parts divide.
        node_ids: Segmentation-tree node id of each part.
        sdf_grid: [K,R,R,R] part SDFs on ShapeTarget's centered grid (SuperFit's [-1, 1]^3 frame).
        label_fn: [N,3] points -> [N] integer labels (nearest lookup on a label grid).
        label_sets: Per part, the [L_k] labels that belong to it.
        planes: Per part, None or a [P,4] array of half-spaces (n, d) from geometric splits.
    """

    def __init__(
        self,
        shape: ShapeTarget,
        node_ids: list[int],
        sdf_grid: torch.Tensor,
        label_fn: Callable[[torch.Tensor], torch.Tensor],
        label_sets: Sequence[Iterable[int]],
        planes: Sequence[ArrayLike | None] | None = None,
    ):
        super().__init__(shape)
        self.node_ids = list(node_ids)
        self.sdf_grid = sdf_grid
        self.label_fn = label_fn
        self.label_sets = [torch.as_tensor(sorted(s), device=sdf_grid.device) for s in label_sets]
        planes = planes if planes is not None else [None] * self.K
        self.planes = [
            None if p is None or len(p) == 0
            else torch.as_tensor(p, dtype=torch.float32, device=sdf_grid.device)
            for p in planes
        ]
        assert len(self.label_sets) == len(self.planes) == self.sdf_grid.shape[0] == self.K

    def member(self, points: torch.Tensor) -> torch.Tensor:
        """Label-set and half-space membership.

        Point p is in part k if its label is in label_sets[k] and it satisfies every half-space
        in planes[k]. Region membership only; whether p is inside the shape is tested separately.

        Args:
            points: [N,3] query points.

        Returns:
            A bool tensor with shape [K, N].
        """
        point_labels = self.label_fn(points)
        in_part = []
        for label_set, planes in zip(self.label_sets, self.planes):
            in_region = torch.isin(point_labels, label_set)
            if planes is not None:
                normals, offsets = planes[:, :3], planes[:, 3]
                in_region &= (points @ normals.T.to(points.dtype) <= offsets).all(dim=1)
            in_part.append(in_region)
        return torch.stack(in_part)

    def subset(self, idx: list[int]) -> Self:
        """The parts at indices `idx`, in that order, as a new GridParts."""
        return type(self)(self.shape, [self.node_ids[i] for i in idx], self.sdf_grid[list(idx)],
                          self.label_fn, [self.label_sets[i].tolist() for i in idx],
                          [self.planes[i] for i in idx])
