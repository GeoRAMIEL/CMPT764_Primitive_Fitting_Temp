"""Batched SH star-domain primitives.

A primitive is a star-shaped solid around a center t. Inside its local affine frame
(rotation R, per-axis scale s) the surface is the radius function on the unit sphere
    r(d) = exp( clamp( sum_{l=2..L} sum_m c_lm Y_lm(d), -3, 3 ) ),
where
    d      a unit direction: a Cartesian unit vector (x, y, z) in the normalized local frame, not spherical
           angles (see `x_loc` below; `directions` in the code)
    l, m   SH degree l = 2..L and order m = -l..l (2l+1 functions per degree)
    L      maximum SH degree (`max_degree`; coefficients above `active_degree` are masked to 0)
    Y_lm   real orthonormal spherical harmonics on the unit sphere (`sh_basis.py`)
    c_lm   SH coefficients, one per (l, m) (parameter `sh_coeffs`,
           [K, (L+1)^2 - 4] for the K primitives, K = `n_prims`); c = 0 means all zero
    -3, 3  clamp bounds on log r (LOG_RADIUS_CLAMP), so r stays in [e^-3, e^3] (about [0.05, 20])
so any coefficients give a valid, non-self-intersecting solid, and c = 0 is exactly the ellipsoid
with semi-axes s. Degrees 0 and 1 are left out: the affine frame already covers size and offset.

Implicit function. The handoff proposes the soft occupancy sigmoid(alpha (1 - rho / r)), where alpha
is a sharpness constant (the counterpart of ResFit's k) and rho, r are defined below; 1 - rho / r is
a unitless relative radial gap. We do not use it. To plug into ResFit's
loss unchanged (its occupancy sigmoid(-tanh(k f) k), with k its sharpness (`occ_sharpness` in
fit.py; transition width ~ 1/k^2), its loss band and its surface-SDF term all
expect world units), we use the distance *along the ray from the center*, in world units:
    f(x) = ||x - t|| * (1 - r / rho) = ||s * d|| * (rho - r),
    x_loc = R^T (x - t) / s,  rho = ||x_loc||,  d = x_loc / rho.
where
    x      query point, world coordinates [3] (`points` in the code)
    t      primitive center, world coordinates [3] (parameter `center`)
    R      rotation, local frame -> world [3,3]; its columns are the primitive's axes
           (property `rotation`, from the parameter `rotation_6d`)
    s      per-axis scale [3], the semi-axes of the base ellipsoid
           (property `scale`; parameter `log_scale` = log s)
    /, *   with s: elementwise (per axis)
    x_loc  x in the normalized local frame (`points_local`, from `to_local()`): centered at t,
           axis-aligned, and scaled so that the base ellipsoid (c = 0) is the unit sphere
    rho    ||x_loc|| (`point_radius`), the distance of x from the center in that normalized frame
           (rho = 1 on the base ellipsoid, rho = 0.5 on its half-size copy, ...)
    d      x_loc / rho, the unit direction of x: a Cartesian unit vector (x, y, z) in the normalized
           local frame; input of the SH basis
    r      r(d) above (`surface_radius`), the surface radius in direction d (normalized frame):
           inside iff rho < r(d), on the surface iff rho = r(d)
    ||s * d||  world length of one normalized unit along d ("stretch" in `ray_sdf`), so that
               ||x - t|| = rho ||s * d|| and the surface point on the same ray is at r ||s * d||
    f      their difference: signed world distance from the surface to x along the ray from t
           through x; < 0 inside, 0 on the surface, > 0 outside
At x = t exactly, d is undefined; `ray_sdf` adds POINT_RADIUS_EPS_SQ under the square root, which gives
d = 0 and f = 0 at that single point (anywhere else near t, f < 0 as it should be).
f has the right sign and exactly the primitive's surface as its zero set; |f| >= the Euclidean
distance (it is not an SDF away from the surface). `pseudo_sdf(normalize=True)` divides by
||grad f|| (first-order distance estimate), as the handoff suggests if a real SDF is needed.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import trimesh
from scipy.spatial import ConvexHull

from .sh_basis import sh_basis, n_coeffs, degree_of_index, fibonacci_sphere

POINT_RADIUS_EPS_SQ = 1e-12   # added to ||x_loc||^2 before the square root: finite gradients at the center
LOG_RADIUS_CLAMP = 3.0        # log r(d) is clamped to [-3, 3]
# Default vertex count of the explicit sphere meshes (exported .obj, coverage test in eval.py).
# 2562 = 10 * 4^4 + 2, the icosphere count after 4 subdivisions (5120 faces); our Fibonacci + convex hull
# triangulation works for any count, this one is just a familiar fine level. Chord error ~0.07% of the radius.
EXPORT_SPHERE_VERTICES = 2562


def rot6d_to_matrix(rot6d):
    """Compute 3x3 rotation matrices from the 6D rotation representation (batched; Zhou et al. 2019).
    [K,6] -> [K,3,3]; the columns are the Gram-Schmidt orthonormalization of the two 3-vectors,
    completed by their cross product."""
    raw_axis_x, raw_axis_y = rot6d[..., :3], rot6d[..., 3:]
    axis_x = F.normalize(raw_axis_x, dim=-1)
    axis_y = F.normalize(raw_axis_y - (axis_x * raw_axis_y).sum(-1, keepdim=True) * axis_x, dim=-1)
    axis_z = torch.cross(axis_x, axis_y, dim=-1)
    return torch.stack([axis_x, axis_y, axis_z], -1)


def matrix_to_rot6d(rotation):
    """[K,3,3] -> [K,6]: the first two columns, the inverse of rot6d_to_matrix for a rotation matrix."""
    return torch.cat([rotation[..., :, 0], rotation[..., :, 1]], -1)


class SHPrimitives(nn.Module):
    """K primitives sharing one max degree `max_degree`. Coefficients of degrees above `active_degree`
    are masked to zero in the forward pass (so they get no gradient and Adam leaves them at 0
    until they are unlocked)."""

    def __init__(self, center, rotation, scale, max_degree=3, sh_coeffs=None):
        super().__init__()
        n_prims = center.shape[0]
        self.max_degree = max_degree                                   # max SH degree L
        self.center = nn.Parameter(center.float().clone())             # primitive centers t, world coordinates [K,3]
        self.rotation_6d = nn.Parameter(matrix_to_rot6d(rotation.float()).clone())  # rotations R, 6D form [K,6]
        # why log_scale: 1. ensure positivity, 2. avoid large gradients when s is small (log s has a smaller gradient)
        self.log_scale = nn.Parameter(torch.log(scale.float().clamp_min(1e-4)).clone())  # log of semi-axes s [K,3]
        n_sh_coeffs = n_coeffs(max_degree) - 4                         # degrees 2..L only
        self.sh_coeffs = nn.Parameter(torch.zeros(n_prims, n_sh_coeffs, device=center.device)
                                      if sh_coeffs is None else sh_coeffs.float().clone())  # c_lm [K,n_sh_coeffs]
        coeff_degree = degree_of_index(max_degree)[4:]                 # degree l of each coefficient
        self.register_buffer("coeff_degree", torch.as_tensor(coeff_degree, device=center.device))
        self.active_degree = max_degree

    # ---- parameters ----
    @property
    def n_prims(self):
        """Number of primitives K."""
        return self.center.shape[0]

    @property
    def rotation(self):
        """Rotation matrices R, local frame -> world [K,3,3]."""
        return rot6d_to_matrix(self.rotation_6d)

    @property
    def scale(self):
        """Per-axis scales s (semi-axes of the base ellipsoid) [K,3]."""
        return torch.exp(self.log_scale)

    def active_sh_coeffs(self):
        """SH coefficients with degrees above `active_degree` masked to 0 [K,n_sh_coeffs]."""
        mask = (self.coeff_degree <= self.active_degree).float()
        return self.sh_coeffs * mask

    def n_params_per_prim(self, degree=None):
        """Minimal parameter count: 3 (center) + 3 (rotation DOF) + 3 (scale) + SH coefficients of
        degrees 2..degree. (The 6D rotation is an optimization convenience: 3 DOF.)"""
        max_deg = self.active_degree if degree is None else degree
        return 9 + n_coeffs(max_deg) - 4

    def subset(self, indices):
        indices = torch.as_tensor(indices, device=self.center.device, dtype=torch.long)
        out = SHPrimitives(self.center[indices].detach(), self.rotation[indices].detach(),
                           self.scale[indices].detach(), self.max_degree, self.sh_coeffs[indices].detach())
        out.active_degree = self.active_degree
        return out

    @staticmethod
    def concat(prims_list):
        """Concatenate a list of SHPrimitives into one, padding the coefficients to the max degree."""
        max_degree = max(prims.max_degree for prims in prims_list)
        padded_coeffs = []
        for prims in prims_list:
            coeffs = prims.active_sh_coeffs().detach()
            n_pad = n_coeffs(max_degree) - 4 - coeffs.shape[1]
            padded_coeffs.append(F.pad(coeffs, (0, n_pad)))
        out = SHPrimitives(torch.cat([prims.center.detach() for prims in prims_list]),
                           torch.cat([prims.rotation.detach() for prims in prims_list]),
                           torch.cat([prims.scale.detach() for prims in prims_list]),
                           max_degree, torch.cat(padded_coeffs))
        out.active_degree = max(prims.active_degree for prims in prims_list)
        return out

    # ---- evaluation ----
    def log_radius(self, directions):
        """directions: [K,N,3] Cartesian unit vectors (x, y, z) in the normalized local frame
        -> [K,N] log r (clamped)."""
        sh_values = sh_basis(directions, self.max_degree)[..., 4:]  # [K,N,n_sh_coeffs]
        log_r = torch.einsum("knm,km->kn", sh_values, self.active_sh_coeffs())
        return torch.clamp(log_r, -LOG_RADIUS_CLAMP, LOG_RADIUS_CLAMP)

    def radius(self, directions):
        """directions: [K,N,3] Cartesian unit vectors (x, y, z) in the normalized local frame
        -> [K,N] surface radius r(d)."""
        return torch.exp(self.log_radius(directions))

    def to_local(self, points, prim_indices=None):
        """points: [N,3] world points -> x_loc [K,N,3] (normalized local frame of each primitive)."""
        center, rotation, scale = self.center, self.rotation, self.scale
        if prim_indices is not None:
            center, rotation, scale = center[prim_indices], rotation[prim_indices], scale[prim_indices]
        offset = points[None] - center[:, None]  # [K,N,3]
        return torch.einsum("knj,kji->kni", offset, rotation) / scale[:, None]

    def ray_sdf(self, points, chunk=None):
        """points: [N,3] -> [K,N] signed distance along the ray from each primitive's center (f above)."""
        if chunk is not None and points.shape[0] > chunk:
            return torch.cat([self.ray_sdf(points[start:start + chunk])
                              for start in range(0, points.shape[0], chunk)], 1)
        points_local = self.to_local(points)
        point_radius = torch.sqrt((points_local * points_local).sum(-1) + POINT_RADIUS_EPS_SQ)  # rho
        # d: [K,N,3] Cartesian unit vectors (x, y, z) in each primitive's normalized local frame
        directions = points_local / point_radius[..., None]
        surface_radius = self.radius(directions)                                               # r(d)
        stretch = torch.linalg.norm(directions * self.scale[:, None], dim=-1)  # ||s * d||: world length of unit local ray
        return stretch * (point_radius - surface_radius)

    def pseudo_sdf(self, points, normalize=True):
        """Gradient-normalized f / ||grad f||: first-order Euclidean distance estimate."""
        points = points.detach().requires_grad_(True)
        sdf = self.ray_sdf(points)
        if not normalize:
            return sdf
        grad = torch.autograd.grad(sdf.sum(), points, create_graph=True)[0]  # sums over K: only valid for K == 1
        assert self.n_prims == 1, "pseudo_sdf(normalize=True) is per primitive"
        return sdf / grad.norm(dim=-1).clamp_min(1e-6)[None]

    @staticmethod
    def occupancy_from_sdf(sdf, sharpness):
        """ResFit's soft occupancy (superfit/optim/fast_opt.py): sigmoid(-tanh(k f) k), k = sharpness."""
        return torch.sigmoid(-torch.tanh(sdf * sharpness) * sharpness)

    def occupancy(self, points, sharpness=10.0):
        return self.occupancy_from_sdf(self.ray_sdf(points), sharpness)

    # ---- explicit meshes (star-shaped => free triangulation of the sphere) ----
    _sphere_cache = {}

    @classmethod
    def sphere_mesh(cls, n_vertices=EXPORT_SPHERE_VERTICES):
        """Unit-sphere mesh shared by all primitives: Fibonacci directions [n_vertices,3] (Cartesian unit
        vectors (x, y, z), used as directions in each primitive's normalized local frame) and outward
        faces [2 n_vertices - 4, 3] (cached per n_vertices).
        Advantage over other sphere triangulations: uniform vertex distribution, no poles, no singularities, no seams."""
        if n_vertices not in cls._sphere_cache:
            # [n_vertices,3] Cartesian unit vectors (x, y, z) on the unit sphere (not spherical angles)
            directions = fibonacci_sphere(n_vertices).numpy()
            faces = ConvexHull(directions).simplices
            # orient outward
            triangles = directions[faces]
            normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
            flip = (normals * triangles.mean(1)).sum(-1) < 0
            faces[flip] = faces[flip][:, ::-1]
            cls._sphere_cache[n_vertices] = (directions.astype(np.float32), faces.astype(np.int64))
        return cls._sphere_cache[n_vertices]

    @torch.no_grad()
    def explicit_vertices(self, n_vertices=EXPORT_SPHERE_VERTICES):
        """World-space vertices [K,n_vertices,3] of every primitive's surface, and the shared faces."""
        # directions_np: [n_vertices,3] Cartesian unit vectors (x, y, z) on the unit sphere
        directions_np, faces = self.sphere_mesh(n_vertices)
        # directions: [K,n_vertices,3] the same vectors, read in each primitive's normalized local frame
        directions = torch.from_numpy(directions_np).to(self.center.device)[None].expand(self.n_prims, -1, -1)
        surface_radius = self.radius(directions)  # [K,n_vertices]
        vertices_local = directions * surface_radius[..., None] * self.scale[:, None]
        vertices = torch.einsum("kij,knj->kni", self.rotation, vertices_local) + self.center[:, None]
        return vertices, faces

    def explicit_meshes(self, n_vertices=EXPORT_SPHERE_VERTICES):
        vertices, faces = self.explicit_vertices(n_vertices)
        return [trimesh.Trimesh(vertices[i].cpu().numpy(), faces, process=False) for i in range(self.n_prims)]

    # Saved state (primitives.npz). Older files use the keys L, t, R, s, c; from_state reads both.
    _OLD_STATE_KEYS = dict(max_degree="L", center="t", rotation="R", scale="s", sh_coeffs="c")

    def state(self):
        return dict(max_degree=self.max_degree, active_degree=self.active_degree,
                    center=self.center.detach().cpu().numpy(),
                    rotation=self.rotation.detach().cpu().numpy(),
                    scale=self.scale.detach().cpu().numpy(),
                    sh_coeffs=self.active_sh_coeffs().detach().cpu().numpy())

    @staticmethod
    def from_state(state, device="cuda"):
        def get(key):
            return state[key] if key in state else state[SHPrimitives._OLD_STATE_KEYS[key]]

        def to_tensor(array):
            return torch.as_tensor(array, device=device)

        prims = SHPrimitives(to_tensor(get("center")), to_tensor(get("rotation")), to_tensor(get("scale")),
                             int(get("max_degree")), to_tensor(get("sh_coeffs")))
        prims.active_degree = int(state["active_degree"])
        return prims
