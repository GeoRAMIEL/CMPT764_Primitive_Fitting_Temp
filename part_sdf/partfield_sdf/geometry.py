"""Stage 0 + SDF grid: input loading, frames, mesh preprocessing, dense SDF.

Frames
------
* "obj frame": coordinates of the input .obj.
* "world" / "npz frame": (V_obj - centroid) * scale, the frame of the course's
  voxel_and_sdf.npz (sdf_points in [-1,1]^3; shape inside the unit sphere).
  centroid = mean of the .obj vertices, scale = 1 / max ||V - centroid||
  (verified to match the provided npz to ~1e-4). All outputs use this frame.
* PartField frame: (world - pf_center) * pf_scale (bbox-normalised to +-0.9).

The provided npz is *not* a dense SDF: it has a 64^3 bool `voxels` grid
(voxels[i,j,k] is the node (x=g[j], y=g[i], z=g[k]), g = linspace(-1,1,64))
and 100k scattered `sdf_points`/`sdf_values` (negative inside). We therefore
compute our own dense SDF grid and validate it against those samples.
"""
import numpy as np
import trimesh
import igl
from scipy import ndimage


# ----------------------------------------------------------------------------- input
def load_input(obj_path, npz_path=None):
    mesh = trimesh.load(obj_path, force="mesh", process=False)
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    npz = None
    if npz_path is not None:
        d = np.load(npz_path)
        npz = {k: d[k] for k in d.files}
        centroid, scale = np.asarray(npz["centroid"], np.float64), float(npz["scale"])
    else:
        centroid = V.mean(0)
        scale = 1.0 / np.linalg.norm(V - centroid, axis=1).max()
    return dict(V_obj=V, F_obj=F, V=(V - centroid) * scale, F=F, centroid=centroid, scale=scale, npz=npz)


def preprocess_mesh(V, F, merge_tol=1e-7, max_edge=None):
    """Merge duplicate vertices, drop degenerate/duplicate faces, optionally split long
    edges (midpoint subdivision; geometry is unchanged).
    Returns V, F, face_origin (index of the input face each output face came from)."""
    face_origin = np.arange(len(F))
    if merge_tol is not None and merge_tol > 0:
        q = np.round(V / merge_tol).astype(np.int64)
        _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
        V = V[first]
        F = inv.reshape(-1)[F]
        ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
        F, face_origin = F[ok], face_origin[ok]
        _, uniq = np.unique(np.sort(F, axis=1), axis=0, return_index=True)
        uniq = np.sort(uniq)
        F, face_origin = F[uniq], face_origin[uniq]
        used = np.unique(F)
        remap = -np.ones(len(V), np.int64)
        remap[used] = np.arange(len(used))
        V, F = V[used], remap[F]
    if max_edge is not None and max_edge > 0:
        e = np.linalg.norm(V[F[:, [1, 2, 0]]] - V[F], axis=-1).max()
        if e > max_edge:
            V, F, idx = trimesh.remesh.subdivide_to_size(V, F, max_edge=max_edge, max_iter=20,
                                                         return_index=True)
            face_origin = face_origin[idx]
    return np.asarray(V, np.float64), np.asarray(F, np.int64), face_origin


def sample_surface(V, F, n, seed=0):
    m = trimesh.Trimesh(V, F, process=False)
    pts, fid = trimesh.sample.sample_surface(m, n, seed=seed)
    return pts, fid


# ----------------------------------------------------------------------------- grid
class Grid:
    """Node grid over [lo, hi]^3, indexing 'ij': value[i,j,k] at (x[i], y[j], z[k])."""

    def __init__(self, res=128, lo=-1.0, hi=1.0):
        self.res, self.lo, self.hi = int(res), float(lo), float(hi)
        self.h = (self.hi - self.lo) / (self.res - 1)
        self.axis = np.linspace(self.lo, self.hi, self.res)

    def points(self):
        X, Y, Z = np.meshgrid(self.axis, self.axis, self.axis, indexing="ij")
        return np.stack([X, Y, Z], -1).reshape(-1, 3)

    def to_index(self, p):
        return (np.asarray(p) - self.lo) / self.h

    def interp(self, vol, p, order=1, mode="nearest"):
        """Trilinear interpolation of a grid volume at world points p (M,3)."""
        idx = self.to_index(p).T
        return ndimage.map_coordinates(vol, idx, order=order, mode=mode)

    def as_dict(self):
        return dict(res=self.res, lo=self.lo, hi=self.hi, voxel_size=self.h, indexing="ij",
                    note="value[i,j,k] is at (lo+i*h, lo+j*h, lo+k*h) in the world/npz frame")


def find_internal_faces(V, F, sdf, grid, offset_vox=0.75, thresh_vox=0.25):
    """Faces buried inside the solid (e.g. overlapping parts of a triangle soup): the SDF
    is clearly negative on both sides of the face (probes at +-offset along the normal)."""
    c = V[F].mean(1)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    nn = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, nn, out=np.zeros_like(n), where=nn > 0)
    d = offset_vox * grid.h
    a = grid.interp(sdf, c + d * n)
    b = grid.interp(sdf, c - d * n)
    return (a < -thresh_vox * grid.h) & (b < -thresh_vox * grid.h)


def udf_nearest(V, F, grid, inside):
    """Signed distance using a given inside mask (flat or grid), plus nearest face ids."""
    d2, fi, _ = igl.point_mesh_squared_distance(grid.points(), V, F)
    shape = (grid.res,) * 3
    udf = np.sqrt(d2).reshape(shape)
    return np.where(inside.reshape(shape), -udf, udf).astype(np.float32), fi.astype(np.int64).reshape(shape)


def compute_sdf_grid(V, F, grid, sign_mode="auto", log=print):
    """Dense SDF on the grid nodes. Unsigned distance and the nearest face come from an
    exact AABB query (libigl); the sign comes from
      'winding'  : generalized winding number > 0.5 (robust for watertight/near-watertight,
                   needs consistently oriented faces),
      'floodfill': nodes farther than ~0.9 voxel from the surface are flood-filled from the
                   grid border; the remaining near-surface nodes take the side found by
                   probing along (node - closest point), which does not depend on face
                   orientation (needed for the sofa: a triangle soup with flipped faces),
      'auto'     : winding if it agrees with floodfill on >99% of nodes, else floodfill.
    Returns sdf (res^3 float32), nearest_face (res^3 int64), info dict."""
    Q = grid.points()
    d2, fi, cp = igl.point_mesh_squared_distance(Q, V, F)
    udf = np.sqrt(d2)
    shape = (grid.res,) * 3

    inside_ff = _floodfill_inside(Q, udf, cp, grid)
    info = {}
    if sign_mode in ("winding", "auto"):
        w = igl.fast_winding_number(V.astype(np.float64), F, Q)
        inside_w = w > 0.5
        agree = float(np.mean(inside_w == inside_ff))
        info["winding_floodfill_agreement"] = agree
        log(f"  sign: winding vs floodfill agreement {agree:.5f}")
    if sign_mode == "winding" or (sign_mode == "auto" and info["winding_floodfill_agreement"] > 0.99):
        inside, info["sign_mode"] = inside_w, "winding"
    else:
        inside, info["sign_mode"] = inside_ff, "floodfill"
    sdf = np.where(inside, -udf, udf).astype(np.float32).reshape(shape)
    return sdf, fi.astype(np.int64).reshape(shape), info


def _floodfill_inside(Q, udf, cp, grid, tau_vox=0.9):
    res, h = grid.res, grid.h
    shape = (res,) * 3
    free = (udf > tau_vox * h).reshape(shape)
    lab, _ = ndimage.label(free)  # 6-connectivity: cannot leak through a 1-voxel-thick shell diagonally
    border = np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(),
                                       lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
    outside = np.isin(lab, border[border > 0])
    inside = ~outside & free                       # confidently inside
    shell = ~free                                  # near-surface: decide by probing
    sidx = np.flatnonzero(shell.ravel())
    q, c = Q[sidx], cp[sidx]
    dvec = q - c
    n = np.linalg.norm(dvec, axis=1, keepdims=True)
    # direction away from the surface; degenerate (node exactly on surface) -> treat as inside
    dirv = np.divide(dvec, n, out=np.zeros_like(dvec), where=n > 1e-12)
    probe = c + dirv * (1.6 * h)
    pi = np.clip(np.round(grid.to_index(probe)).astype(np.int64), 0, res - 1)
    probe_out = outside[pi[:, 0], pi[:, 1], pi[:, 2]] & (n[:, 0] > 1e-12)
    inside_flat = inside.ravel().copy()
    inside_flat[sidx] = ~probe_out
    return inside_flat


def validate_sdf_against_samples(sdf, grid, pts, vals):
    """Compare the grid SDF (trilinear) with provided exact samples near the shape."""
    g = grid.interp(sdf, pts)
    near = np.abs(vals) < 0.1
    return dict(
        sign_agreement_all=float(np.mean((g < 0) == (vals < 0))),
        sign_agreement_near=float(np.mean((g[near] < 0) == (vals[near] < 0))),
        mae_near=float(np.mean(np.abs(g[near] - vals[near]))),
        mae_all=float(np.mean(np.abs(g - vals))),
    )


def voxels_iou(sdf, grid, npz_voxels):
    """IoU of our occupancy, sampled on the npz's 64^3 node grid, with the provided voxels."""
    g = np.linspace(-1, 1, npz_voxels.shape[0])
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    occ = grid.interp(sdf, np.stack([X, Y, Z], -1).reshape(-1, 3)).reshape(X.shape) <= 0
    occ = occ.transpose(1, 0, 2)  # npz convention: voxels[i,j,k] <-> (x=g[j], y=g[i], z=g[k])
    return float((occ & npz_voxels).sum() / max(1, (occ | npz_voxels).sum()))
