"""Stage 2: face adjacency, agglomerative clustering, and the full (truncated) merge tree.

[PartField] `run_part_clustering.py::solve_clustering` runs
AgglomerativeClustering(connectivity=face_adjacency, n_clusters=1) on L2-normalised
per-face features and saves only flat labels per K. Changes here:
  * keep `children_` and `distances_` (compute_distances=True) and export the tree,
    truncated at K_max leaves (2*K_max-1 nodes), leaves relabelled 0..K_max-1;
  * the face adjacency builders are vectorised re-implementations of PartField's
    `construct_face_adjacency_matrix_facemst` (shared-edge adjacency + KNN-MST bridges
    between components, optionally + all KNN edges) and `..._naive`; the pure-Python
    originals take minutes on the 200k-face sofa. One difference: faces around a
    non-manifold edge are chained instead of fully connected (same components).
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.spatial import cKDTree
from sklearn.cluster import AgglomerativeClustering


def edge_adjacency(F):
    nF = len(F)
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    fid = np.tile(np.arange(nF), 3)
    _, inv = np.unique(e, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    order = np.lexsort((fid, inv))
    inv, fid = inv[order], fid[order]
    same = inv[1:] == inv[:-1]
    r, c = fid[:-1][same], fid[1:][same]
    keep = r != c
    return r[keep], c[keep]


def face_adjacency(V, F, mode="mst", k=10, log=print):
    """mode: 'mst' (PartField --option 1), 'mst_knn' (--option 1 --with_knn True),
    'naive' (--option 0: chain components through one random face each)."""
    nF = len(F)
    r, c = edge_adjacency(F)
    A = coo_matrix((np.ones(len(r)), (r, c)), shape=(nF, nF)).tocsr()
    A = A + A.T
    ncomp, comp = connected_components(A, directed=False)
    log(f"  adjacency: {nF} faces, {ncomp} edge-connected components")
    rows, cols = [r], [c]
    if ncomp > 1 and mode == "naive":
        rng = np.random.default_rng(0)
        reps = np.array([rng.choice(np.flatnonzero(comp == i)) for i in range(ncomp)])
        rows.append(reps[:-1]); cols.append(reps[1:])
    elif mode in ("mst", "mst_knn") and (ncomp > 1 or mode == "mst_knn"):
        cen = V[F].mean(1)
        dist, idx = cKDTree(cen).query(cen, k=k + 1)
        qi = np.repeat(np.arange(nF), k + 1)
        qj, qd = idx.ravel(), dist.ravel()
        m = qi != qj
        qi, qj, qd = qi[m], qj[m], qd[m]
        if ncomp > 1:
            # Kruskal over components using the KNN edges between different components
            # (= adding MST edges that join different components, in ascending order).
            inter = comp[qi] != comp[qj]
            ci, cj, d, fi, fj = comp[qi][inter], comp[qj][inter], qd[inter], qi[inter], qj[inter]
            o = np.argsort(d, kind="stable")
            ci, cj, d, fi, fj = ci[o], cj[o], d[o], fi[o], fj[o]
            M = minimum_spanning_tree(coo_matrix((d + 1e-12, (ci, cj)), shape=(ncomp, ncomp)).tocsr())
            M = M.tocoo()
            # map each chosen component pair back to its shortest face pair
            key = np.minimum(ci, cj) * ncomp + np.maximum(ci, cj)
            _, first = np.unique(key, return_index=True)  # sorted by d -> first is shortest
            lut = dict(zip(key[first].tolist(), first.tolist()))
            sel = [lut[min(a, b) * ncomp + max(a, b)] for a, b in zip(M.row.tolist(), M.col.tolist())]
            rows.append(fi[sel]); cols.append(fj[sel])
            n2, _ = connected_components(coo_matrix((np.ones(sum(map(len, rows))),
                                         (np.concatenate(rows), np.concatenate(cols))), shape=(nF, nF)),
                                         directed=False)
            log(f"  adjacency: {n2} components after MST bridging")
        if mode == "mst_knn":
            rows.append(qi); cols.append(qj)
    r, c = np.concatenate(rows), np.concatenate(cols)
    A = coo_matrix((np.ones(len(r), np.float32), (r, c)), shape=(nF, nF)).tocsr()
    A = ((A + A.T) > 0).astype(np.float32)
    return A


def cluster_tree(face_feat, adjacency, K_max=20, face_area=None):
    """Agglomerative (Ward) clustering on L2-normalised face features with a face adjacency
    constraint; returns the tree truncated at K_max leaves.

    Node ids: leaves 0..K-1 (sorted by descending surface area), internal nodes K..2K-2 in
    merge order, root = 2K-2. `cuts[K']` lists the node ids forming the K'-cluster partition."""
    X = face_feat / np.linalg.norm(face_feat, axis=1, keepdims=True)
    n = len(X)
    K = int(min(K_max, n))
    ac = AgglomerativeClustering(n_clusters=1, connectivity=adjacency, linkage="ward",
                                 compute_distances=True).fit(X)
    children, heights = ac.children_, ac.distances_

    # union-find over the first n-K merges -> K clusters
    parent = np.arange(2 * n - 1)

    def find(a):
        root = a
        while parent[root] != root:
            root = parent[root]
        while parent[a] != root:
            parent[a], a = root, parent[a]
        return root

    for i in range(n - K):
        a, b = children[i]
        parent[a] = n + i
        parent[b] = n + i
    sk_label = np.array([find(i) for i in range(n)])   # sklearn node id of each face's cluster
    sk_leaves = np.unique(sk_label)
    assert len(sk_leaves) == K, (len(sk_leaves), K)
    area = face_area if face_area is not None else np.ones(n)
    leaf_area = np.array([area[sk_label == s].sum() for s in sk_leaves])
    order = np.argsort(-leaf_area, kind="stable")
    sk_to_ours = {int(sk_leaves[o]): j for j, o in enumerate(order)}
    leaf_face_labels = np.array([sk_to_ours[int(s)] for s in sk_label], dtype=np.int32)

    def leaf_height(sk_id):
        return float(heights[sk_id - n]) if sk_id >= n else 0.0

    nodes = []
    for j, o in enumerate(order):
        s = int(sk_leaves[o])
        nodes.append(dict(id=j, parent=None, children=[], leaf_ids=[j], merge_height=leaf_height(s),
                          n_faces=int((leaf_face_labels == j).sum()), area=float(leaf_area[o])))
    for i in range(n - K, n - 1):
        a, b = (sk_to_ours[int(x)] for x in children[i])
        nid = len(nodes)
        sk_to_ours[n + i] = nid
        nodes.append(dict(id=nid, parent=None, children=[a, b],
                          leaf_ids=sorted(nodes[a]["leaf_ids"] + nodes[b]["leaf_ids"]),
                          merge_height=float(heights[i]),
                          n_faces=nodes[a]["n_faces"] + nodes[b]["n_faces"],
                          area=nodes[a]["area"] + nodes[b]["area"]))
        nodes[a]["parent"] = nodes[b]["parent"] = nid

    # partitions for every K' (undo merges from the root down)
    cuts, cur = {}, set(range(K))
    cuts[K] = sorted(cur)
    for nid in range(K, 2 * K - 1):
        cur -= set(nodes[nid]["children"]); cur.add(nid)
        cuts[2 * K - 1 - nid] = sorted(cur)
    return dict(nodes=nodes, K=K, root=2 * K - 2, cuts=cuts), leaf_face_labels
