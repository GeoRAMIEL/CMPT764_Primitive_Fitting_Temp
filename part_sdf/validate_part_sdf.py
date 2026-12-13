"""Validation checklist (handoff §5.5) for run_part_sdf.py outputs. New script.

Usage: python validate_part_sdf.py <out_root> [shape ...]   -> prints a table, writes <out_root>/validation.json
"""
import json
import os
import sys

import numpy as np
import trimesh
from scipy import ndimage

from partfield_sdf.geometry import Grid


def load_nodes(d, tree):
    out = {}
    for n in tree["nodes"]:
        z = np.load(f"{d}/parts/node_{n['id']:02d}.npz")
        out[n["id"]] = {k: z[k] for k in z.files}
    return out


def validate(d):
    tree = json.load(open(f"{d}/tree.json"))
    frame = json.load(open(f"{d}/frame.json"))
    summ = json.load(open(f"{d}/summary.json"))
    g = frame["grid"]
    grid = Grid(g["res"], g["lo"], g["hi"])
    h = grid.h
    src = np.load(f"{d}/source_sdf.npz")["sdf"]
    inside = src <= 0
    K = tree["K"]
    nodes = load_nodes(d, tree)
    leaves = [n for n in tree["nodes"] if not n["children"]]
    R = {}

    # 1. leaves partition the source occupancy
    cnt = np.zeros(src.shape, np.int16)
    for n in leaves:
        cnt += nodes[n["id"]]["occupancy"]
    R["unlabelled_inside_voxels"] = int((inside & (cnt == 0)).sum())
    R["multi_labelled_voxels"] = int((cnt > 1).sum())
    R["labelled_outside_voxels"] = int((~inside & (cnt > 0)).sum())

    # 2. leaf connectivity: every 26-component touches the outer boundary layer of the solid
    band = inside & (ndimage.distance_transform_edt(inside) <= np.sqrt(3) + 1e-6)  # outer boundary layer
    st = np.ones((3, 3, 3), bool)
    n_disconnected, n_floating = 0, 0
    for n in leaves:
        occ = nodes[n["id"]]["occupancy"]
        if not occ.any():
            continue
        cc, nc = ndimage.label(occ, structure=st)
        n_disconnected += int(nc > 1)
        touching = np.unique(cc[occ & band])
        n_floating += int(nc - len(touching[touching > 0]))
    R["leaves_with_multiple_components"] = n_disconnected
    R["floating_components"] = n_floating

    # 3. internal node occupancy == union of children
    bad = 0
    for n in tree["nodes"]:
        if n["children"]:
            u = np.zeros(src.shape, bool)
            for c in n["children"]:
                u |= nodes[c]["occupancy"]
            bad += int((u != nodes[n["id"]]["occupancy"]).sum())
    R["internal_union_mismatch_voxels"] = bad
    root = nodes[tree["root"]]
    R["root_equals_source"] = bool(np.array_equal(root["occupancy"], inside))

    # 3b. SDF zero set vs label occupancy (differs only near cuts because of the blur)
    mism, cut_near = 0, 0
    for n in leaves:
        z = nodes[n["id"]]
        m = (z["sdf"].astype(np.float32) <= 0) != z["occupancy"]
        mism += int(m.sum())
        cut_near += int((m & ndimage.binary_dilation(z["cut_mask"], st, iterations=2)).sum())
    R["leaf_sdf_sign_vs_occupancy_mismatch_frac_of_inside"] = mism / max(1, inside.sum())
    R["  ...of which near cut faces"] = cut_near / max(1, mism)

    # 4. part SDF zero level set matches the source surface away from cuts
    mesh = trimesh.load(f"{d}/mesh_used.ply", process=False)
    pts, _ = trimesh.sample.sample_surface(mesh, 50_000, seed=1)
    src_at = np.abs(grid.interp(src, pts))
    leaf_sdf = np.stack([nodes[n["id"]]["sdf"].astype(np.float32) for n in leaves])
    lab = np.argmin(leaf_sdf, axis=0)  # leaf whose SDF is smallest
    idx = np.floor(grid.to_index(pts)).astype(int)
    errs, base = [], []
    for j, n in enumerate(leaves):
        z = nodes[n["id"]]
        corners_ok = np.ones(len(pts), bool)
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    ii = np.clip(idx + [dx, dy, dz], 0, grid.res - 1)
                    corners_ok &= (lab[ii[:, 0], ii[:, 1], ii[:, 2]] == j) & ~z["cut_mask"][ii[:, 0], ii[:, 1], ii[:, 2]]
        if corners_ok.any():
            v = np.abs(grid.interp(z["sdf"].astype(np.float32), pts[corners_ok]))
            errs.append(v); base.append(src_at[corners_ok])
    errs, base = np.concatenate(errs), np.concatenate(base)
    R["surface_pts_checked_frac"] = len(errs) / len(pts)
    R["part_sdf_mae_at_surface_vox"] = float(errs.mean() / h)
    R["source_sdf_mae_at_surface_vox"] = float(base.mean() / h)
    union = leaf_sdf.min(0)
    R["union_of_leaf_sdfs_mae_at_surface_vox"] = float(np.abs(grid.interp(union, pts)).mean() / h)
    R["union_vs_source_max_abs_diff_near_surface_vox"] = float(
        np.abs(union - src)[np.abs(src) < 2 * h].max() / h)

    # provided samples: the root reproduces them exactly; leaves' min reproduces them away from cuts
    if "sample_sdf" in root:
        sv = root["sample_sdf"]
        ls = np.stack([nodes[n["id"]]["sample_sdf"] for n in leaves]).min(0)
        near = np.abs(sv) < 0.05
        R["samples_leafunion_mae_near_surface"] = float(np.abs(ls[near] - sv[near]).mean())

    # 5/6. interior agreement, runtime
    R["interior_agreement_geodesic_vs_feature"] = summ["interior_agreement"]
    R["runtime_total_s"] = summ["timings_s"]["total"]
    R["runtime_s"] = {k: round(v, 1) for k, v in summ["timings_s"].items()}
    R["source_sdf_check"] = summ.get("source_sdf_check")
    return R


def main():
    root = sys.argv[1]
    shapes = sys.argv[2:] or sorted(x for x in os.listdir(root) if os.path.exists(f"{root}/{x}/tree.json"))
    allr = {}
    for s in shapes:
        allr[s] = validate(f"{root}/{s}")
        print(f"== {s}")
        for k, v in allr[s].items():
            print(f"  {k}: {round(v, 5) if isinstance(v, float) else v}")
    json.dump(allr, open(f"{root}/validation.json", "w"), indent=1)


if __name__ == "__main__":
    main()
