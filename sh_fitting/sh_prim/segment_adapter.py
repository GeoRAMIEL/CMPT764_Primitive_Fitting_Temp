"""Segmenter interface + PartField adapter (handoff Step A; our code).

`load_shape(obj)` builds the whole-shape target exactly as SuperFit's baseline does
(superfit.utils.mesh_preprocess.cd_based_process_mesh_to_sdf: normalized to SuperFit's frame,
v_sf = s * (v_obj + t), watertight re-meshing), so metrics compare with outputs/superfit_default.

`PartFieldTree` reads our PartField pipeline's output (PartField/partfield_sdf, see its README;
outputs/partfield_sdf/<shape>/): tree.json (hierarchical merge tree, cuts[K]),
leaf_voxel_labels.npz["final"] (interior leaf labels, 128^3 npz-frame node grid) and
parts/node_XX.npz["sdf"] (per-node part SDF). Everything is resampled into SuperFit's frame:
    npz frame q = (v_obj - centroid) * sc   ->   v_sf = a q + b,  a = s/sc,  b = s (centroid + t).
Any other segmenter can be used by providing the same `parts(node_ids) -> PartSet` and `children(id)`.

Beyond the PartField tree (its leaves, K_max = 20), a node that still needs splitting is cut
geometrically (2-means = bisector half-space); those "virtual" nodes have ids >= 1000.
Nodes with less than `min_volume_frac` of the shape's interior (e.g. sofa leaves that are
surface-only, with no interior voxels) are dropped.
"""
import json
import os
import subprocess
import sys

import numpy as np
import torch as th

from geolipi.torch_compute import Sketcher
from superfit.utils.mesh_preprocess import cd_based_process_mesh_to_sdf, extract_mesh, \
    normalize_to_unit_cube_with_transform

from .grids import sample_grid, nearest_grid
from .targets import ShapeTarget, GridParts, ResFitSampling

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def load_shape(obj, sampling=ResFitSampling(), data_resolution=256):
    sk = Sketcher(resolution=data_resolution, n_dims=3)
    mesh_sf, _, _ = cd_based_process_mesh_to_sdf(obj, sk)
    _, t_sf, s_sf = normalize_to_unit_cube_with_transform(extract_mesh(obj))
    shape = ShapeTarget(mesh_sf, sampling)
    shape.frame = dict(t=np.asarray(t_sf).tolist(), s=float(s_sf), formula="v_sf = s * (v_obj + t)")
    return shape


def ensure_partfield(obj, npz, pf_root, name):
    """Run our PartField pipeline if its outputs for this shape are missing."""
    out = os.path.join(pf_root, name)
    if os.path.exists(os.path.join(out, "tree.json")):
        return out
    cmd = [sys.executable, "run_part_sdf.py", "--obj", os.path.abspath(obj), "--out", os.path.abspath(pf_root)]
    if npz:
        cmd += ["--npz", os.path.abspath(npz)]
    print("[segment] running PartField:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=os.path.join(ROOT, "PartField"), check=True)
    return out


class PartFieldTree:
    def __init__(self, pf_dir, shape: ShapeTarget, device="cuda", min_volume_frac=0.002):
        self.dir = pf_dir
        self.min_volume_frac = min_volume_frac
        self.virtual = {}   # geometric-split nodes: id -> dict(parent, leaf_ids, planes, sdf)
        self._vol = {}
        self.shape = shape
        self.device = device
        frame = json.load(open(f"{pf_dir}/frame.json"))
        self.tree = json.load(open(f"{pf_dir}/tree.json"))
        self.nodes = {n["id"]: n for n in self.tree["nodes"]}
        self.root = self.tree["root"]
        c = np.asarray(frame["world_from_obj"]["centroid"], np.float32)
        sc = float(frame["world_from_obj"]["scale"])
        g = frame["grid"]
        assert g["lo"] == -1.0 and g["hi"] == 1.0 and g["indexing"] == "ij"
        t_sf, s_sf = np.asarray(shape.frame["t"], np.float32), shape.frame["s"]
        self.a = s_sf / sc
        self.b = th.tensor(s_sf * (c + t_sf), device=device)
        sys.path.insert(0, os.path.join(ROOT, "PartField"))
        from partfield_sdf import volume as vol  # our PartField pipeline
        lab = np.load(f"{pf_dir}/leaf_voxel_labels.npz")["final"]
        self.labels = th.from_numpy(vol.extend_labels(lab).astype(np.int64)).to(device)
        self._sdf_cache = {}
        self._next_vid = 1000  # virtual node ids start here (PartField ids are < 2*K_max)

    def to_npz(self, p_sf):
        return (p_sf - self.b) / self.a

    def label_fn(self, p_sf):
        return nearest_grid(self.labels, self.to_npz(p_sf))

    def node_sdf_sf(self, nid):
        """Part SDF of a node on the ShapeTarget's centered SF grid (SF units)."""
        if nid not in self._sdf_cache:
            d = np.load(f"{self.dir}/parts/node_{nid:02d}.npz")["sdf"].astype(np.float32)
            vol_t = th.from_numpy(d).to(self.device)
            q = self.to_npz(self.shape.sdf_grid_pts)
            s = sample_grid(vol_t, q, align_corners=True) * self.a
            outside_box = (q.abs() > 1).any(-1)
            # outside the PartField box, fall back to the whole-shape SDF (all parts are inside it)
            s = th.where(outside_box, th.maximum(s, self.shape.sdf_grid.reshape(-1)), s)
            self._sdf_cache[nid] = s.reshape((self.shape.sdf_res,) * 3)
        return self._sdf_cache[nid]

    # ---- nodes: PartField tree nodes + virtual nodes from geometric splits ----
    def is_virtual(self, nid):
        return nid in self.virtual

    def leaf_ids(self, nid):
        return self.virtual[nid]["leaf_ids"] if self.is_virtual(nid) else self.nodes[nid]["leaf_ids"]

    def planes(self, nid):
        return self.virtual[nid]["planes"] if self.is_virtual(nid) else []

    def sdf(self, nid):
        if self.is_virtual(nid):
            return self.virtual[nid]["sdf"]
        return self.node_sdf_sf(nid)

    def volume_frac(self, nid):
        """Interior volume of the node as a fraction of the shape's (on the SF part-SDF grid)."""
        if nid not in self._vol:
            self._vol[nid] = float((self.sdf(nid) <= 0).sum()) / float((self.shape.sdf_grid <= 0).sum())
        return self._vol[nid]

    def parts(self, node_ids):
        node_ids = list(node_ids)
        sdf = th.stack([self.sdf(n) for n in node_ids])
        return GridParts(self.shape, node_ids, sdf, self.label_fn,
                         [self.leaf_ids(n) for n in node_ids],
                         [np.asarray(self.planes(n), np.float32) if self.planes(n) else None for n in node_ids])

    def children(self, nid, geometric=True):
        """PartField children with enough volume; for a leaf (or if PartField gives fewer than
        two such children), a geometric 2-means split. [] if the node is too small to split."""
        ch = [] if self.is_virtual(nid) else list(self.nodes[nid].get("children") or [])
        ch = [c for c in ch if self.volume_frac(c) >= self.min_volume_frac]
        if len(ch) >= 2:
            return ch
        if len(ch) == 1:  # the other child is (near) empty: the node is that child
            return self.children(ch[0], geometric)
        if geometric and self.volume_frac(nid) >= 2 * self.min_volume_frac:
            return self.geometric_split(nid)
        return []

    def geometric_split(self, nid, iters=20):
        """2-means on the node's interior grid points. The 2-means partition is the half-space cut
        by the bisector plane of the two centroids, so each child is the parent intersected with a
        half-space, and its part SDF is max(parent SDF, signed plane distance)."""
        pts = self.shape.sdf_grid_pts
        sdf = self.sdf(nid).reshape(-1)
        x = pts[sdf <= 0]
        if x.shape[0] < 16:
            return []
        mu = x.mean(0)
        _, _, V = th.linalg.svd(x - mu, full_matrices=False)
        proj = (x - mu) @ V[0]
        c = th.stack([x[proj <= 0].mean(0), x[proj > 0].mean(0)])  # deterministic init along the major axis
        for _ in range(iters):
            a = ((x[:, None] - c[None]) ** 2).sum(-1).argmin(1)
            c = th.stack([x[a == j].mean(0) if (a == j).any() else c[j] for j in range(2)])
        n = c[1] - c[0]
        n = n / n.norm().clamp_min(1e-9)
        d = float(n @ (c[0] + c[1]) / 2)
        out = []
        for sign in (1.0, -1.0):  # child 0: n.p <= d ; child 1: -n.p <= -d
            plane = [float(v) for v in (sign * n).tolist()] + [sign * d]
            vid = self._next_vid
            self._next_vid += 1
            plane_sdf = pts @ (sign * n) - sign * d
            self.virtual[vid] = dict(parent=nid, leaf_ids=self.leaf_ids(nid),
                                     planes=self.planes(nid) + [plane],
                                     sdf=th.maximum(sdf, plane_sdf).reshape(sdf_shape(self.shape)))
            out.append(vid)
        out = [v for v in out if self.volume_frac(v) >= self.min_volume_frac]
        return out if len(out) == 2 else []

    def cut(self, K):
        return [n for n in self.tree["cuts"][str(K)] if self.volume_frac(n) >= self.min_volume_frac]

    def depth(self, nid):
        d = 0
        while True:
            parent = self.virtual[nid]["parent"] if self.is_virtual(nid) else self.nodes[nid]["parent"]
            if parent is None:
                return d
            nid = parent
            d += 1


def sdf_shape(shape):
    return (shape.sdf_res,) * 3


class GeometricTree(PartFieldTree):
    """No segmenter: the root is the whole shape and every split is geometric (2-means).
    Used for synthetic tests and as the 'no PartField' ablation."""

    def __init__(self, shape: ShapeTarget, device="cuda", min_volume_frac=0.002):
        self.shape = shape
        self.device = device
        self.min_volume_frac = min_volume_frac
        self.virtual, self._vol, self._next_vid = {}, {}, 1000
        self.root = 0
        self.nodes = {0: dict(id=0, parent=None, children=[], leaf_ids=[0])}
        self.tree = dict(cuts={"1": [0]})

    def node_sdf_sf(self, nid):
        assert nid == 0
        return self.shape.sdf_grid

    def label_fn(self, p):
        return th.zeros(p.shape[0], dtype=th.long, device=p.device)
