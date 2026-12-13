"""PartField -> hierarchical part tree -> per-part SDFs (new script, CMPT464 project).

Example:
  python run_part_sdf.py --shapes_root ../reference_models_processed --out ../outputs/partfield_sdf
  python run_part_sdf.py --obj some.obj [--npz some.npz] --out ../outputs/partfield_sdf

Per shape it writes (see segmentation_experiment_handoff.md §5.4):
  mesh_used.ply, face_origin.npy, frame.json, source_sdf.npz,
  partfield/part_planes.pt, partfield/face_feat.npy,
  tree.json, leaf_face_labels.npy, leaf_face_labels_original.npy, leaf_voxel_labels.npz,
  parts/node_<id>.npz (+ .obj), vis/, summary.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import trimesh
from skimage import measure

PARTFIELD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "PartField")  # upstream submodule
sys.path.insert(0, PARTFIELD)  # for `partfield.*`, used by partfield_sdf.encoder

from partfield_sdf import geometry as geo  # noqa: E402
from partfield_sdf import tree as tr  # noqa: E402
from partfield_sdf import volume as vol  # noqa: E402
from partfield_sdf.encoder import PartFieldEncoder, partfield_normalization  # noqa: E402


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--shapes_root", default=None, help="folder of <name>/<name>.obj (+ voxel_and_sdf.npz)")
    p.add_argument("--shapes", nargs="*", default=None)
    p.add_argument("--obj", default=None)
    p.add_argument("--npz", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--ckpt", default=os.path.join(PARTFIELD, "model/model_objaverse.ckpt"))
    p.add_argument("--K_max", type=int, default=20)
    p.add_argument("--res", type=int, default=128, help="SDF grid resolution over [-1,1]^3 (world frame)")
    p.add_argument("--sign", default="auto", choices=["auto", "winding", "floodfill"])
    p.add_argument("--max_edge", type=float, default=0.05, help="split longer mesh edges (world units); 0=off")
    p.add_argument("--keep_internal", action="store_true", help="do not drop faces buried inside the solid")
    p.add_argument("--adjacency", default="mst", choices=["mst", "mst_knn", "naive"])
    p.add_argument("--interior", default="geodesic", choices=["geodesic", "feature"],
                   help="labelling used for the part SDFs; both are always computed and compared")
    p.add_argument("--smooth_sigma", type=float, default=1.5, help="interior label smoothing (voxels); 0=off")
    p.add_argument("--region_blur", type=float, default=1.0, help="blur of the cut (region) SDF (voxels)")
    p.add_argument("--seed_band", type=float, default=1.0, help="seed depth in voxels")
    p.add_argument("--n_pc", type=int, default=100_000, help="surface points fed to PartField")
    p.add_argument("--pts_per_face", type=int, default=0, help="0 = auto (<=1000, ~2e7 samples total)")
    p.add_argument("--no_meshes", action="store_true", help="skip marching-cubes part meshes")
    p.add_argument("--sdf_dtype", default="float16", choices=["float16", "float32"])
    p.add_argument("--vis_K", type=int, nargs="*", default=[2, 4, 8, 12, 16, 20])
    return p.parse_args()


def palette(n):
    import matplotlib
    cmap = matplotlib.colormaps["tab20"]
    return (np.array([cmap(i % 20)[:3] for i in range(n)]) * 255).astype(np.uint8)


def run_shape(name, obj, npz, out, enc, a):
    T = {}
    os.makedirs(f"{out}/partfield", exist_ok=True)
    os.makedirs(f"{out}/parts", exist_ok=True)
    os.makedirs(f"{out}/vis", exist_ok=True)
    log = lambda *s: print(f"[{name}]", *s, flush=True)

    # ---- stage 0: input, preprocessing, SDF grid
    t = time.time()
    inp = geo.load_input(obj, npz)
    V, F, face_origin = geo.preprocess_mesh(inp["V"], inp["F"], max_edge=a.max_edge or None)
    log(f"mesh: {len(inp['F'])} faces -> {len(F)} after merge/subdivision")
    grid = geo.Grid(a.res)
    sdf_src, nearest_face, sinfo = geo.compute_sdf_grid(V, F, grid, a.sign, log=log)
    sdf_check = {}
    if inp["npz"] is not None:
        sdf_check = geo.validate_sdf_against_samples(sdf_src, grid, inp["npz"]["sdf_points"], inp["npz"]["sdf_values"])
        sdf_check["voxel_iou_vs_npz"] = geo.voxels_iou(sdf_src, grid, inp["npz"]["voxels"])
        log("source SDF vs provided samples:", {k: round(v, 4) for k, v in sdf_check.items()})
    n_internal = 0
    if not a.keep_internal:
        internal = geo.find_internal_faces(V, F, sdf_src, grid)
        n_internal = int(internal.sum())
        if n_internal:
            F, face_origin = F[~internal], face_origin[~internal]
            used = np.unique(F)
            remap = -np.ones(len(V), np.int64)
            remap[used] = np.arange(len(used))
            V, F = V[used], remap[F]
            # keep the sign from the full mesh; distances/nearest faces from the outer surface only
            sdf_src, nearest_face = geo.udf_nearest(V, F, grid, sdf_src <= 0)
        log(f"dropped {n_internal} internal faces -> {len(F)} faces")
    T["stage0_input_sdf"] = time.time() - t

    # ---- stage 1: PartField features
    t = time.time()
    pf_center, pf_scale = partfield_normalization(V)
    pts, _ = geo.sample_surface(V, F, a.n_pc, seed=0)
    planes = enc.encode((pts - pf_center) * pf_scale)
    ppf = a.pts_per_face or int(np.clip(2e7 // len(F), 10, 1000))
    face_feat = enc.face_features(planes, (V - pf_center) * pf_scale, F, ppf).cpu().numpy()
    torch.cuda.synchronize()
    T["stage1_partfield"] = time.time() - t
    log(f"PartField: planes {tuple(planes.shape)}, {ppf} samples/face, {T['stage1_partfield']:.1f}s")

    # ---- stage 2: clustering tree
    t = time.time()
    mesh_used = trimesh.Trimesh(V, F, process=False)
    face_area = mesh_used.area_faces
    A = tr.face_adjacency(V, F, mode=a.adjacency, log=log)
    tree, leaf_face = tr.cluster_tree(face_feat, A, K_max=a.K_max, face_area=face_area)
    K = tree["K"]
    T["stage2_tree"] = time.time() - t
    log(f"tree: K={K}, {len(tree['nodes'])} nodes, {T['stage2_tree']:.1f}s")

    # ---- stage 3: interior labels
    t = time.time()
    seed_lab, inside, seeds = vol.seed_labels(sdf_src, nearest_face, leaf_face, grid.h, a.seed_band)
    lab_geo, _ = vol.geodesic_labels(inside, seed_lab)
    T["stage3a_geodesic"] = time.time() - t
    t = time.time()
    qfn = lambda p: enc.query(planes, p, pf_center, pf_scale)
    lab_feat, lab_feat_raw = vol.feature_labels(inside, seed_lab, grid, qfn, face_feat, leaf_face, face_area, K)
    T["stage3b_feature"] = time.time() - t
    n_in = int(inside.sum())
    agree = float((lab_geo[inside] == lab_feat[inside]).mean())
    agree_raw = float((lab_geo[inside] == lab_feat_raw[inside]).mean())
    log(f"interior: {n_in} inside nodes, geodesic vs feature agreement {agree:.4f} (raw {agree_raw:.4f})")
    lab = lab_geo if a.interior == "geodesic" else lab_feat
    t = time.time()
    lab = vol.smooth_labels(lab, inside, seeds, K, a.smooth_sigma)
    T["stage3c_smooth"] = time.time() - t
    log(f"smoothing changed {float((lab[inside] != (lab_geo if a.interior == 'geodesic' else lab_feat)[inside]).mean()):.4f} of inside nodes")

    # ---- stage 4: part SDFs for every node
    t = time.time()
    full_lab = vol.extend_labels(lab)
    S = inp["npz"]
    has_samples = S is not None
    if has_samples:
        sp, sv = S["sdf_points"], S["sdf_values"]
    dt = np.float16 if a.sdf_dtype == "float16" else np.float32
    for node in tree["nodes"]:
        sdf_part, s_reg, cut, occ = vol.node_part_sdf(sdf_src, full_lab, node["leaf_ids"], grid.h,
                                                      blur=a.region_blur)
        node["n_inside_voxels"] = int(occ.sum())
        node["volume"] = float(occ.sum() * grid.h ** 3)
        if occ.any():
            ijk = np.argwhere(occ)
            node["bbox"] = [(grid.lo + ijk.min(0) * grid.h).tolist(), (grid.lo + ijk.max(0) * grid.h).tolist()]
        else:
            node["bbox"] = None
        node["n_cut_voxels"] = int(cut.sum())
        extra = {}
        if has_samples:
            reg_s = grid.interp(np.where(np.isfinite(s_reg), s_reg, -1e3).astype(np.float32), sp)
            extra = dict(sample_sdf=np.maximum(sv, reg_s).astype(np.float32), sample_cut=reg_s >= sv)
        np.savez_compressed(f"{out}/parts/node_{node['id']:02d}.npz", sdf=sdf_part.astype(dt),
                            occupancy=occ, cut_mask=cut, **extra)
        if not a.no_meshes and occ.any() and not occ.all():
            vv, ff, _, _ = measure.marching_cubes(sdf_part, 0.0, spacing=(grid.h,) * 3)
            trimesh.Trimesh(vv + grid.lo, ff, process=False).export(f"{out}/parts/node_{node['id']:02d}.obj")
    T["stage4_part_sdfs"] = time.time() - t

    # ---- save everything else
    mesh_used.export(f"{out}/mesh_used.ply")
    np.save(f"{out}/face_origin.npy", face_origin)
    np.save(f"{out}/leaf_face_labels.npy", leaf_face)
    # labels on the original .obj faces (each original face: label of the most area among its pieces)
    orig = np.full(len(inp["F"]), -1, np.int32)
    w = np.zeros((len(inp["F"]), K))
    np.add.at(w, (face_origin, leaf_face), face_area)
    has = w.sum(1) > 0
    orig[has] = w[has].argmax(1)
    np.save(f"{out}/leaf_face_labels_original.npy", orig)
    np.savez_compressed(f"{out}/leaf_voxel_labels.npz", geodesic=lab_geo.astype(np.int8),
                        feature=lab_feat.astype(np.int8), feature_raw=lab_feat_raw.astype(np.int8),
                        final=lab.astype(np.int8),
                        primary=np.array(a.interior))
    np.savez_compressed(f"{out}/source_sdf.npz", sdf=sdf_src.astype(np.float32))
    torch.save({"part_planes": planes.cpu(), "center": pf_center, "scale": pf_scale}, f"{out}/partfield/part_planes.pt")
    np.save(f"{out}/partfield/face_feat.npy", face_feat.astype(np.float16))
    frame = dict(world_from_obj=dict(centroid=inp["centroid"].tolist(), scale=inp["scale"],
                                     formula="world = (v_obj - centroid) * scale"),
                 partfield_from_world=dict(center=pf_center.tolist(), scale=pf_scale,
                                           formula="pf = (world - center) * scale"),
                 grid=grid.as_dict(), source_sdf_sign=sinfo)
    json.dump(frame, open(f"{out}/frame.json", "w"), indent=1)
    tree_out = dict(K=K, root=tree["root"], interior_method=a.interior,
                    cuts={str(k): v for k, v in tree["cuts"].items()}, nodes=tree["nodes"])
    json.dump(tree_out, open(f"{out}/tree.json", "w"), indent=1)

    # ---- visualisation
    t = time.time()
    pal = palette(2 * K)
    for k in a.vis_K:
        if k > K:
            continue
        cut_nodes = tree["cuts"][k]
        leaf_to_node = np.zeros(K, np.int64)
        for j, nid in enumerate(cut_nodes):
            leaf_to_node[tree["nodes"][nid]["leaf_ids"]] = j
        m = trimesh.Trimesh(V, F, process=False)
        m.visual.face_colors = np.c_[pal[leaf_to_node[leaf_face]], np.full(len(F), 255)]
        m.export(f"{out}/vis/segmentation_K{k:02d}.ply")
    save_slices(f"{out}/vis/interior_slices.png", inside, lab_geo, lab_feat, lab, pal, name)
    T["vis"] = time.time() - t
    T["total"] = sum(T.values())
    summary = dict(shape=name, n_faces_input=int(len(inp["F"])), n_faces_used=int(len(F)),
                   n_internal_faces_dropped=n_internal, K=K,
                   n_inside_voxels=n_in, interior_agreement=agree, interior_agreement_raw_feature=agree_raw,
                   source_sdf_check=sdf_check, source_sdf_sign=sinfo, timings_s=T, args=vars(a))
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
    log("timings:", {k: round(v, 1) for k, v in T.items()})


def save_slices(path, inside, lab_geo, lab_feat, lab_raw, pal, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ijk = np.argwhere(inside)
    c = ((ijk.min(0) + ijk.max(0)) // 2) if len(ijk) else np.array(inside.shape) // 2
    rows = [("geodesic (a)", lab_geo), ("feature (b, cleaned)", lab_feat), ("final (smoothed primary)", lab_raw)]
    fig, ax = plt.subplots(4, 3, figsize=(12, 15))
    for ax_i, (axis, nm) in enumerate(zip(range(3), "xyz")):
        sl = [slice(None)] * 3
        sl[axis] = c[axis]
        sl = tuple(sl)
        for r, (title, L) in enumerate(rows):
            img = np.full(L[sl].shape + (3,), 255, np.uint8)
            m = L[sl] >= 0
            img[m] = pal[L[sl][m]]
            ax[r, ax_i].imshow(np.transpose(img, (1, 0, 2)), origin="lower")
            ax[r, ax_i].set_title(f"{title}, {nm}={c[axis]}")
        dis = np.full(L[sl].shape + (3,), 255, np.uint8)
        ins = inside[sl]
        dis[ins] = 200
        dis[ins & (lab_geo[sl] != lab_feat[sl])] = (220, 30, 30)
        ax[3, ax_i].imshow(np.transpose(dis, (1, 0, 2)), origin="lower")
        ax[3, ax_i].set_title(f"disagreement (a vs b cleaned), {nm}")
    for x in ax.ravel():
        x.set_xticks([]); x.set_yticks([])
    fig.suptitle(f"{name}: leaf labels on mid slices")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main():
    a = parse()
    jobs = []
    if a.obj:
        n = os.path.splitext(os.path.basename(a.obj))[0]
        jobs.append((n, a.obj, a.npz))
    else:
        names = a.shapes or sorted(os.listdir(a.shapes_root))
        for n in names:
            d = os.path.join(a.shapes_root, n)
            npz = os.path.join(d, "voxel_and_sdf.npz")
            jobs.append((n, os.path.join(d, f"{n}.obj"), npz if os.path.exists(npz) else None))
    enc = PartFieldEncoder(a.ckpt)
    torch.manual_seed(0)
    for n, obj, npz in jobs:
        run_shape(n, obj, npz, os.path.join(a.out, n), enc, a)


if __name__ == "__main__":
    main()
