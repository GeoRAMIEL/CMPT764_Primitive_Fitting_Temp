"""
Adapt partfield's segmentation tree to superfit's fitting frame

The adapter loads per-node sdf and leaf labels from part_sdf pipeline. Nodes that need future refinement
can be split geomatrically using 2 means. GeometricTree provides the same interface w/out partfield segmentation
"""
import json
import os
import subprocess
import sys

import numpy as np
import torch as th

from geolipi.torch_compute import Sketcher
from superfit.utils.mesh_preprocess import cd_based_process_mesh_to_sdf, extract_mesh, normalize_to_unit_cube_with_transform

from .grids import sample_grid, nearest_grid
from .targets import ShapeTarget, GridParts, ResFitSampling

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def load_shape(obj, sampling=ResFitSampling(), data_resolution=256):
    """
    preprocess the meshg in the same frame as the superfit baseline
    """
    sk = Sketcher(resolution=data_resolution, n_dims=3)
    mesh_sf, _, _ = cd_based_process_mesh_to_sdf(obj, sk)
    _, translation, scale = normalize_to_unit_cube_with_transform(extract_mesh(obj))
    
    shape = ShapeTarget(mesh_sf, sampling)
    shape.frame = dict(
        t=np.asarray(translation).tolist(),
        s=float(scale),
        formula="v_sf = s * (v_obj + t)"
    )
    return shape


def ensure_partfield(obj, npz, pf_root, name):
    """
    run our PartField pipeline if its outputs for this shape are missing
    """
    out = os.path.join(pf_root, name)
    if os.path.exists(os.path.join(out, "tree.json")):
        return out
        
    cmd = [sys.executable, "run_part_sdf.py", "--obj", os.path.abspath(obj), "--out", os.path.abspath(pf_root)]
    if npz:
        cmd += ["--npz", os.path.abspath(npz)]

    print("[segment] running PartField:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=os.path.join(ROOT, "part_sdf"), check=True)
    return out


class PartFieldTree:
    """
    expose partfield nodes and additional geometric splits as fitting parts
    """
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
        sys.path.insert(0, os.path.join(ROOT, "part_sdf"))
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
        """
        resample a partfield node sdf to the centered superfit grid
        """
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

    # nodes: PartField tree nodes + virtual nodes from geometric splits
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
        """
        return fractions of shape's interior in this node
        """
        if nid not in self._vol:
            node_vol = (self.sdf(nid) <= 0).sum()
            shape_vol = (self.shape.sdf_grid <= 0).sum()
            self._vol[nid] = float(node_vol) / max(float(shape_vol), 1e-9)
        return self._vol[nid]

    def parts(self, node_ids):
        """
        build fitting target for given tree nodes
        """
        node_ids = list(node_ids)
        sdf = th.stack([self.sdf(n) for n in node_ids])
        label_sets = [set(self.leaf_ids(n)) for n in node_ids]
        planes = []
        for n in node_ids:
            p = self.planes(n)
            planes.append(np.asarray(p, np.float32) if p else None)
        return GridParts(self.shape, node_ids, sdf, self.label_fn, label_sets, planes)
    
    def children(self, nid, geometric=True):
        """
        return partField children with enough volume or geometric split
        """
        ch = [] 
        if not self.is_virtual(nid):
            ch = list(self.nodes[nid].get("children") or [])
        ch = [c for c in ch if self.volume_frac(c) >= self.min_volume_frac]

        if len(ch) >= 2:
            return ch
        if len(ch) == 1:  # the other child is (near) empty: the node is that child
            return self.children(ch[0], geometric)
        if geometric and self.volume_frac(nid) >= 2 * self.min_volume_frac:
            return self.geometric_split(nid)
        return []

    def geometric_split(self, nid, iters=20):
        """
        split a node by bisector of 2 means
        """
        pts = self.shape.sdf_grid_pts
        sdf = self.sdf(nid).reshape(-1)
        interior_pts = pts[sdf <= 0]
        if interior_pts.shape[0] < 16:
            return []

        # init 2 means along major pca axis
        mu = interior_pts.mean(0)
        _, _, V = th.linalg.svd(interior_pts - mu, full_matrices=False)
        proj = (interior_pts - mu) @ V[0]
        c = th.stack([interior_pts[proj <= 0].mean(0), interior_pts[proj > 0].mean(0)])  # deterministic init along the major axis
        for _ in range(iters):
            a = ((interior_pts[:, None] - c[None]) ** 2).sum(-1).argmin(1)
            c = th.stack([interior_pts[a == j].mean(0) if (a == j).any() else c[j] for j in range(2)])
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
        """
        return a stored k cut of the tree excluding nodes that are too small to fit
        """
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
    """
    Use whole shape as root and perform geometric splits
    """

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
