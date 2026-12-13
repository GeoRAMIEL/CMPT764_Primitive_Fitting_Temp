"""Stages 3-4: label the interior of the shape with leaf ids, then build a part SDF for
every tree node. All of this is new code (not from PartField)."""
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

_OFFSETS = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)
                     if (a, b, c) > (0, 0, 0)])  # 13 half-neighbourhood offsets of the 26-neighbourhood


def seed_labels(sdf, nearest_face, leaf_face_labels, h, band=1.0):
    """Seeds: inside nodes on the outer boundary of the solid (within band*sqrt(3) voxels of an
    outside node, i.e. its 26-neighbours for band=1) take the label of their nearest face.
    Using distance-to-outside rather than distance-to-any-face keeps faces buried inside
    the solid (triangle soups such as the sofa) from seeding interior labels."""
    inside = sdf <= 0
    d_out = ndimage.distance_transform_edt(inside)   # voxels to the nearest outside node
    seeds = inside & (d_out <= band * np.sqrt(3) + 1e-6)
    lab = np.full(sdf.shape, -1, np.int32)
    lab[seeds] = leaf_face_labels[nearest_face[seeds]]
    return lab, inside, seeds


def geodesic_labels(inside, seed_lab):
    """(a) Multi-source Dijkstra restricted to inside nodes (26-connectivity, Euclidean step
    lengths in voxels); each node takes the label of its geodesically nearest seed, so labels
    never jump across gaps of empty space."""
    shape = inside.shape
    idx = -np.ones(shape, np.int64)
    pts = np.argwhere(inside)
    idx[inside] = np.arange(len(pts))
    rows, cols, w = [], [], []
    for off in _OFFSETS:
        q = pts + off
        ok = np.all((q >= 0) & (q < np.array(shape)), axis=1)
        p0, q = pts[ok], q[ok]
        j = idx[q[:, 0], q[:, 1], q[:, 2]]
        m = j >= 0
        rows.append(idx[p0[m, 0], p0[m, 1], p0[m, 2]]); cols.append(j[m])
        w.append(np.full(m.sum(), np.linalg.norm(off)))
    n = len(pts)
    G = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    seed_flat = seed_lab[inside]
    src = np.flatnonzero(seed_flat >= 0)
    dist, _, sources = dijkstra(G, directed=False, indices=src, min_only=True, return_predecessors=True)
    lab_flat = np.where(sources >= 0, seed_flat[np.maximum(sources, 0)], -1)
    out = np.full(shape, -1, np.int32)
    out[inside] = lab_flat
    return fill_unlabelled(out, inside), dist


def feature_labels(inside, seed_lab, grid, query_fn, face_feat, leaf_face_labels, face_area, K):
    """(b) Assign each inside node to the leaf whose (area-weighted, normalised) mean face
    feature has the highest cosine similarity with the PartField feature queried at the node.
    Then clean up: per leaf keep only components that contain one of its own seeds."""
    ff = face_feat / np.linalg.norm(face_feat, axis=1, keepdims=True)
    proto = np.stack([(ff[leaf_face_labels == k] * face_area[leaf_face_labels == k, None]).sum(0)
                      for k in range(K)])
    proto /= np.linalg.norm(proto, axis=1, keepdims=True)
    pts = grid.lo + np.argwhere(inside) * grid.h
    feat = query_fn(pts)                                   # (M,448) torch
    feat = feat / feat.norm(dim=1, keepdim=True)
    import torch
    sim = feat @ torch.as_tensor(proto, dtype=feat.dtype, device=feat.device).T
    lab = np.full(inside.shape, -1, np.int32)
    lab[inside] = sim.argmax(1).cpu().numpy().astype(np.int32)
    raw = lab.copy()
    lab = keep_seeded_components(lab, seed_lab, K)
    return fill_unlabelled(lab, inside), raw


def keep_seeded_components(lab, seed_lab, K):
    out = lab.copy()
    st = np.ones((3, 3, 3), bool)
    for k in range(K):
        m = lab == k
        if not m.any():
            continue
        cc, n = ndimage.label(m, structure=st)
        good = np.unique(cc[m & (seed_lab == k)])
        out[m & ~np.isin(cc, good[good > 0])] = -1
    return out


def fill_unlabelled(lab, inside):
    """Inside nodes with label -1 take the label of the nearest labelled inside node."""
    missing = inside & (lab < 0)
    if not missing.any():
        return lab
    _, ind = ndimage.distance_transform_edt(lab < 0, return_indices=True)
    out = lab.copy()
    out[missing] = lab[ind[0][missing], ind[1][missing], ind[2][missing]]
    return out


def smooth_labels(lab, inside, seeds, K, sigma=1.5):
    """Majority-vote smoothing: Gaussian-blur each leaf's one-hot indicator (sigma in voxels)
    and take the arg-max inside the shape. Removes jagged/sliver cuts inherited from the
    per-face surface labels. Seeds may change label too (the surface split becomes slightly
    smoother than the face labels). Fragments not touching the surface band of their own
    label are reassigned to neighbours afterwards."""
    if sigma <= 0:
        return lab
    best = np.full(lab.shape, -1.0, np.float32)
    out = np.full(lab.shape, -1, np.int32)
    for k in range(K):
        m = lab == k
        if not m.any():
            continue
        s = ndimage.gaussian_filter(m.astype(np.float32), sigma)
        upd = s > best
        best[upd], out[upd] = s[upd], k
    out[~inside] = -1
    out = keep_seeded_components(out, np.where(seeds, out, -1), K)
    return fill_unlabelled(out, inside)


def extend_labels(lab):
    """Nearest-label transform: every grid node (outside ones too) gets the label of the
    nearest labelled (inside) node."""
    _, ind = ndimage.distance_transform_edt(lab < 0, return_indices=True)
    return lab[ind[0], ind[1], ind[2]]


def region_sdf(region, h, blur=1.0):
    """Signed distance (world units) to the boundary of a boolean node region; the boundary
    is placed half-way between region and non-region nodes. A small Gaussian blur (voxels)
    removes the voxel staircase (distance fields stay ~1-Lipschitz under blurring)."""
    if region.all():
        return np.full(region.shape, -np.inf, np.float32)
    d_out = ndimage.distance_transform_edt(~region)  # >0 outside the region
    d_in = ndimage.distance_transform_edt(region)    # >0 inside the region
    s = np.where(region, -(d_in - 0.5), d_out - 0.5).astype(np.float32)
    if blur > 0:
        s = ndimage.gaussian_filter(s, blur)
    return s * h


def node_part_sdf(sdf_src, full_lab, leaf_ids, h, cut_band=1.0, blur=1.0):
    """sdf_part = max(sdf_source, sdf_region): the intersection of the shape with the node's
    label region. Exact along the original surface, approximate across cut faces.
    cut_mask marks nodes within `cut_band` voxels of the part's zero level set where the
    region (cut) is the active constraint, i.e. not on the source surface."""
    region = np.isin(full_lab, leaf_ids)
    s_reg = region_sdf(region, h, blur)
    sdf_part = np.maximum(sdf_src, s_reg)
    cut = (np.abs(sdf_part) <= cut_band * h) & (s_reg >= sdf_src)
    # occupancy is label-based (exact partition of the source's inside nodes); the SDF's
    # zero set can differ from it by < ~1 voxel across cut faces because of the blur.
    occ = (sdf_src <= 0) & region
    return sdf_part, s_reg, cut, occ
