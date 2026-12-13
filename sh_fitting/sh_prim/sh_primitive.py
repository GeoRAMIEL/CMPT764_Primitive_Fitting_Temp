"""Batched SH star-domain primitives (our code).

A primitive is a star-shaped solid around a center t. Inside its local affine frame
(rotation R, per-axis scale s) the surface is the radius function on the unit sphere
    r(d) = exp( clamp( sum_{l=2..L} sum_m c_lm Y_lm(d), -3, 3 ) ),
so any coefficients give a valid, non-self-intersecting solid, and c = 0 is exactly the ellipsoid
with semi-axes s. Degrees 0 and 1 are left out: the affine frame already covers size and offset.

Implicit function. The handoff proposes occ = sigmoid(alpha (1 - rho / r)). To plug into ResFit's
loss unchanged (its occupancy sigmoid(-tanh(k f) k), its loss band and its surface-SDF term all
expect world units), we use the distance *along the ray from the center*, in world units:
    f(x) = ||x - t|| * (1 - r / rho) = ||s * d|| * (rho - r),
    x_loc = R^T (x - t) / s,  rho = ||x_loc||,  d = x_loc / rho.
f has the right sign and exactly the primitive's surface as its zero set; |f| >= the Euclidean
distance (it is not an SDF away from the surface). `pseudo_sdf(normalize=True)` divides by
||grad f|| (first-order distance estimate), as the handoff suggests if a real SDF is needed.
"""
import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F
import trimesh
from scipy.spatial import ConvexHull

from .sh_basis import sh_basis, n_coeffs, degree_of_index, fibonacci_sphere

RHO_EPS2 = 1e-12
LOG_R_CLAMP = 3.0


def rot6d_to_matrix(r6):
    """[K,6] -> [K,3,3], columns = Gram-Schmidt of the two 3-vectors (Zhou et al. 2019)."""
    a1, a2 = r6[..., :3], r6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = th.cross(b1, b2, dim=-1)
    return th.stack([b1, b2, b3], -1)


def matrix_to_rot6d(R):
    return th.cat([R[..., :, 0], R[..., :, 1]], -1)


class SHPrimitives(nn.Module):
    """K primitives sharing one max degree L. Coefficients of degrees above `active_degree`
    are masked to zero in the forward pass (so they get no gradient and Adam leaves them at 0
    until they are unlocked)."""

    def __init__(self, t, R, s, L=3, c=None):
        super().__init__()
        K = t.shape[0]
        self.L = L
        self.t = nn.Parameter(t.float().clone())
        self.rot6 = nn.Parameter(matrix_to_rot6d(R.float()).clone())
        self.log_s = nn.Parameter(th.log(s.float().clamp_min(1e-4)).clone())
        n_c = n_coeffs(L) - 4
        self.c = nn.Parameter(th.zeros(K, n_c, device=t.device) if c is None else c.float().clone())
        deg = degree_of_index(L)[4:]
        self.register_buffer("deg", th.as_tensor(deg, device=t.device))
        self.active_degree = L

    # ---- parameters ----
    @property
    def K(self):
        return self.t.shape[0]

    @property
    def R(self):
        return rot6d_to_matrix(self.rot6)

    @property
    def s(self):
        return th.exp(self.log_s)

    def coeffs(self):
        mask = (self.deg <= self.active_degree).float()
        return self.c * mask

    def n_params_per_prim(self, degree=None):
        """Minimal parameter count: 3 (t) + 3 (rotation DOF) + 3 (scale) + SH coefficients of
        degrees 2..degree. (The 6D rotation is an optimization convenience: 3 DOF.)"""
        L = self.active_degree if degree is None else degree
        return 9 + n_coeffs(L) - 4

    def subset(self, idx):
        idx = th.as_tensor(idx, device=self.t.device, dtype=th.long)
        p = SHPrimitives(self.t[idx].detach(), self.R[idx].detach(), self.s[idx].detach(), self.L,
                         self.c[idx].detach())
        p.active_degree = self.active_degree
        return p

    @staticmethod
    def concat(prims):
        L = max(p.L for p in prims)
        cs = []
        for p in prims:
            c = p.coeffs().detach()
            pad = n_coeffs(L) - 4 - c.shape[1]
            cs.append(F.pad(c, (0, pad)))
        out = SHPrimitives(th.cat([p.t.detach() for p in prims]), th.cat([p.R.detach() for p in prims]),
                           th.cat([p.s.detach() for p in prims]), L, th.cat(cs))
        out.active_degree = max(p.active_degree for p in prims)
        return out

    # ---- evaluation ----
    def log_radius(self, d):
        """d: [K,N,3] unit directions (local frame) -> [K,N] log r (clamped)."""
        Y = sh_basis(d, self.L)[..., 4:]  # [K,N,M]
        lr = th.einsum("knm,km->kn", Y, self.coeffs())
        return th.clamp(lr, -LOG_R_CLAMP, LOG_R_CLAMP)

    def radius(self, d):
        return th.exp(self.log_radius(d))

    def local(self, x, idx=None):
        """x: [N,3] world points -> x_loc [K,N,3]."""
        t, R, s = self.t, self.R, self.s
        if idx is not None:
            t, R, s = t[idx], R[idx], s[idx]
        v = x[None] - t[:, None]  # [K,N,3]
        return th.einsum("knj,kji->kni", v, R) / s[:, None]

    def ray_sdf(self, x, chunk=None):
        """x: [N,3] -> [K,N] signed distance along the ray from each primitive's center."""
        if chunk is not None and x.shape[0] > chunk:
            return th.cat([self.ray_sdf(x[a:a + chunk]) for a in range(0, x.shape[0], chunk)], 1)
        xl = self.local(x)
        rho = th.sqrt((xl * xl).sum(-1) + RHO_EPS2)
        d = xl / rho[..., None]
        r = self.radius(d)
        stretch = th.linalg.norm(d * self.s[:, None], dim=-1)  # ||s * d||: world length of unit local ray
        return stretch * (rho - r)

    def pseudo_sdf(self, x, normalize=True):
        """Gradient-normalized f / ||grad f||: first-order Euclidean distance estimate."""
        x = x.detach().requires_grad_(True)
        f = self.ray_sdf(x)
        if not normalize:
            return f
        g = th.autograd.grad(f.sum(), x, create_graph=True)[0]  # sums over K: only valid for K == 1
        assert self.K == 1, "pseudo_sdf(normalize=True) is per primitive"
        return f / g.norm(dim=-1).clamp_min(1e-6)[None]

    @staticmethod
    def occupancy_from_sdf(f, k):
        """ResFit's soft occupancy (superfit/optim/fast_opt.py): sigmoid(-tanh(k f) k)."""
        return th.sigmoid(-th.tanh(f * k) * k)

    def occupancy(self, x, k=10.0):
        return self.occupancy_from_sdf(self.ray_sdf(x), k)

    # ---- explicit meshes (star-shaped => free triangulation of the sphere) ----
    _sphere_cache = {}

    @classmethod
    def sphere_mesh(cls, n=2562):
        if n not in cls._sphere_cache:
            d = fibonacci_sphere(n).numpy()
            faces = ConvexHull(d).simplices
            # orient outward
            tri = d[faces]
            nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            flip = (nrm * tri.mean(1)).sum(-1) < 0
            faces[flip] = faces[flip][:, ::-1]
            cls._sphere_cache[n] = (d.astype(np.float32), faces.astype(np.int64))
        return cls._sphere_cache[n]

    @th.no_grad()
    def explicit_vertices(self, n=2562):
        d_np, faces = self.sphere_mesh(n)
        d = th.from_numpy(d_np).to(self.t.device)[None].expand(self.K, -1, -1)
        r = self.radius(d)  # [K,n]
        v_loc = d * r[..., None] * self.s[:, None]
        v = th.einsum("kij,knj->kni", self.R, v_loc) + self.t[:, None]
        return v, faces

    def explicit_meshes(self, n=2562):
        v, faces = self.explicit_vertices(n)
        return [trimesh.Trimesh(v[i].cpu().numpy(), faces, process=False) for i in range(self.K)]

    def state(self):
        return dict(L=self.L, active_degree=self.active_degree, t=self.t.detach().cpu().numpy(),
                    R=self.R.detach().cpu().numpy(), s=self.s.detach().cpu().numpy(),
                    c=self.coeffs().detach().cpu().numpy())

    @staticmethod
    def from_state(st, device="cuda"):
        f = lambda a: th.as_tensor(a, device=device)
        p = SHPrimitives(f(st["t"]), f(st["R"]), f(st["s"]), int(st["L"]), f(st["c"]))
        p.active_degree = int(st["active_degree"])
        return p
