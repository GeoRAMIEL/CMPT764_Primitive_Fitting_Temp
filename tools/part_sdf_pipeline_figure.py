"""Slide figure (16:9) of the mesh -> part SDF pipeline (part_sdf/), drawn from a finished output folder.

  1 input mesh                    2 PartField face labels (one tree cut)   3 seeds: boundary voxels take
                                                                             the nearest face's label
  4 geodesic propagation inside   5 part SDF of one node:                  6 all part SDFs of the cut
    + smoothing                     max(sdf_shape, sdf_region)               (marching cubes, exploded)

Panels 3-5 are slices of the 128^3 grid at constant x (side view); panels 1, 2, 6 are rendered from the
same side. Seeds are recomputed from the source SDF exactly as volume.seed_labels does; their labels are
read from the geodesic labels (a seed is its own nearest seed).

Usage: python tools/part_sdf_pipeline_figure.py [outputs/partfield_sdf/dog] [--K 8] [--slice auto] [--out ...]
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import moderngl  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import render_compare as rc  # noqa: E402
from render_partfield import face_buffer  # noqa: E402  (also sets the camera distance to 4.0)

ROOT = Path(__file__).resolve().parents[1]
VIEW = (90, 12)                # (azimuth, elevation): looking along -x, i.e. at the x = const slices
RENDER_RES = 900
SLICE_AXIS = 0                 # x
PART_COLORS = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948", "#b07aa1", "#ff9da7",
               "#9c755f", "#bab0ac", "#86bcb6", "#d37295"]
INSIDE_GREY = "#e3e3e3"
CUT_COLOR = "#d6249f"


def leaf_to_part(tree, K):
    """Leaf id -> index of the part (0..K-1) in the K-part cut."""
    mapping = -np.ones(tree["K"], int)
    for part, node_id in enumerate(tree["cuts"][str(K)]):
        mapping[tree["nodes"][node_id]["leaf_ids"]] = part
    return mapping


def render_buffer(ctx, prog, buf):
    image = rc.render(ctx, prog, buf, *VIEW)
    return np.asarray(image)


def crop_common(images, pad=12):
    """Crop renders to the union of their non-white bounding boxes (same scale in every panel)."""
    mask = np.zeros(images[0].shape[:2], bool)
    for img in images:
        mask |= (img < 250).any(-1)
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    r0, r1 = max(rows[0] - pad, 0), min(rows[-1] + pad, mask.shape[0])
    c0, c1 = max(cols[0] - pad, 0), min(cols[-1] + pad, mask.shape[1])
    return [img[r0:r1, c0:c1] for img in images]


def slice_extent(grid, ijk_shape):
    """Slice at constant x: array axes (j = y, k = z); z horizontal, y up. Voxel centers at lo + i*h."""
    lo, h = grid["lo"], grid["voxel_size"]
    return (lo - h / 2, lo + (ijk_shape[1] - 0.5) * h, lo - h / 2, lo + (ijk_shape[0] - 0.5) * h)


def show_slice(ax, image, grid, **kw):
    ax.imshow(image, origin="lower", extent=slice_extent(grid, image.shape), interpolation="nearest", **kw)


def frame_slice(ax, inside_slice, grid, margin=0.12):
    """Zoom to the shape and mirror z, so the slice matches the renders (screen-right = -z there)."""
    lo, h = grid["lo"], grid["voxel_size"]
    ys, zs = np.nonzero(inside_slice)
    ax.set_xlim(lo + zs.max() * h + margin, lo + zs.min() * h - margin)   # reversed: mirrored z
    ax.set_ylim(lo + ys.min() * h - margin, lo + ys.max() * h + margin)
    ax.set_aspect("equal")


def badge(ax, number, title, subtitle):
    ax.set_title("", pad=0)
    ax.text(0.0, 1.02, f"{number}", transform=ax.transAxes, fontsize=15, fontweight="bold", color="white",
            ha="left", va="bottom", bbox=dict(boxstyle="circle,pad=0.25", fc="#333333", ec="none"))
    ax.annotate(title, xy=(0.0, 1.02), xycoords="axes fraction", xytext=(26, 0), textcoords="offset points",
                fontsize=13.5, fontweight="bold", ha="left", va="bottom")
    ax.text(0.5, -0.03, subtitle, transform=ax.transAxes, fontsize=10.5, ha="center", va="top", color="#333333")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dir", nargs="?", default=str(ROOT / "outputs/partfield_sdf/dog"))
    parser.add_argument("--K", type=int, default=8, help="tree cut shown (number of parts)")
    parser.add_argument("--slice", default="auto", help="x index of the slice, or 'auto' (most parts)")
    parser.add_argument("--node", default="auto", help="node id for panel 5, or 'auto' (highest part)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    folder = Path(args.dir)
    name = folder.name
    out = Path(args.out) if args.out else ROOT / "outputs/partfield_sdf/figures" / f"part_sdf_pipeline_{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)

    tree = json.load(open(folder / "tree.json"))
    grid = json.load(open(folder / "frame.json"))["grid"]
    cut_nodes = tree["cuts"][str(args.K)]
    leaf_part = leaf_to_part(tree, args.K)
    palette = np.array([matplotlib.colors.to_rgb(PART_COLORS[i % len(PART_COLORS)]) for i in range(args.K)])

    # ---- grid data
    sdf_src = np.load(folder / "source_sdf.npz")["sdf"].astype(np.float32)
    labels = np.load(folder / "leaf_voxel_labels.npz")
    geodesic, final = labels["geodesic"].astype(int), labels["final"].astype(int)
    inside = sdf_src <= 0
    seeds = inside & (ndimage.distance_transform_edt(inside) <= np.sqrt(3) + 1e-6)   # as volume.seed_labels

    part_of_voxel = np.where(final >= 0, leaf_part[np.maximum(final, 0)], -1)
    if args.slice == "auto":   # near half only (x >= 0), the side the renders show
        def score(i):
            sl = np.take(part_of_voxel, i, SLICE_AXIS)
            return len(set(sl[sl >= 0].tolist())) * 1e6 + (sl >= 0).sum()
        first_near = int(np.ceil(-grid["lo"] / grid["voxel_size"]))
        slice_index = max(range(first_near, sdf_src.shape[SLICE_AXIS]), key=score)
    else:
        slice_index = int(args.slice)
    x_value = grid["lo"] + slice_index * grid["voxel_size"]

    if args.node == "auto":   # the part whose voxels sit highest (largest mean y), e.g. a head
        def mean_y(node_id):
            occ = np.isin(final, tree["nodes"][node_id]["leaf_ids"])
            return np.argwhere(occ)[:, 1].mean() if occ.any() else -1
        node_id = max(cut_nodes, key=mean_y)
    else:
        node_id = int(args.node)
    node_part = cut_nodes.index(node_id)
    part_npz = np.load(folder / "parts" / f"node_{node_id:02d}.npz")
    sdf_part, cut_mask = part_npz["sdf"].astype(np.float32), part_npz["cut_mask"]

    take = lambda volume: np.take(volume, slice_index, SLICE_AXIS)   # noqa: E731
    sdf_src_s, inside_s, seeds_s = take(sdf_src), take(inside), take(seeds)
    geodesic_part_s = np.where(take(geodesic) >= 0, leaf_part[np.maximum(take(geodesic), 0)], -1)
    final_part_s = take(part_of_voxel)
    sdf_part_s, cut_s = take(sdf_part), take(cut_mask)

    # ---- renders (panels 1, 2, 6)
    mesh = trimesh.load(folder / "mesh_used.ply", process=False)
    leaf_face = np.load(folder / "leaf_face_labels.npy")
    part_meshes, part_cols = [], []
    center = mesh.vertices.mean(0)
    for part, nid in enumerate(cut_nodes):
        path = folder / "parts" / f"node_{nid:02d}.obj"
        if path.exists():
            m = trimesh.load(path, process=False)
            m.vertices = m.vertices + (m.vertices.mean(0) - center) * 0.35   # exploded view
            part_meshes.append(m)
            part_cols.append(palette[part])
    rc.RES = RENDER_RES
    ctx = moderngl.create_standalone_context(backend="egl")
    ctx.enable(moderngl.DEPTH_TEST)
    prog = ctx.program(vertex_shader=rc.VERT, fragment_shader=rc.FRAG)
    renders = [render_buffer(ctx, prog, face_buffer([mesh], [(0.72, 0.72, 0.74)])),
               render_buffer(ctx, prog, face_buffer([mesh], [palette[leaf_part[leaf_face]]])),
               render_buffer(ctx, prog, face_buffer(part_meshes, part_cols))]
    renders = crop_common(renders)

    # ---- figure: 16:9, two rows of three
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), facecolor="white",
                             gridspec_kw=dict(left=0.02, right=0.98, top=0.86, bottom=0.07, wspace=0.10, hspace=0.32))
    fig.suptitle(f"From mesh to part SDFs  ({name}, {args.K}-part cut)", fontsize=20, fontweight="bold", y=0.975)
    fig.text(0.5, 0.915, "PartField labels the surface; the inside of the shape is labelled by us, "
                         "then every tree node gets its own SDF", ha="center", fontsize=12.5, color="#444444")
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    label_cmap = ListedColormap(np.vstack([matplotlib.colors.to_rgb(INSIDE_GREY), palette]))
    def label_image(parts, mask):   # 0 = inside without label, 1..K = parts, NaN = outside   # noqa: E301
        img = np.where(mask, parts + 1.0, np.nan)
        img[(mask) & (parts < 0)] = 0
        return img

    ax = axes[0, 0]
    ax.imshow(renders[0])
    badge(ax, 1, "input mesh", "watertight mesh + dense source SDF on a 128³ grid")

    ax = axes[0, 1]
    ax.imshow(renders[1])
    badge(ax, 2, "PartField: surface labels", "face features → clustering tree → labels per face")

    ax = axes[0, 2]
    seed_parts = np.where(seeds_s, geodesic_part_s, -1)
    show_slice(ax, label_image(seed_parts, inside_s), grid, cmap=label_cmap, vmin=-0.5, vmax=args.K + 0.5)
    ax.contour(*np.meshgrid(np.arange(sdf_src_s.shape[1]) * grid["voxel_size"] + grid["lo"],
                            np.arange(sdf_src_s.shape[0]) * grid["voxel_size"] + grid["lo"]),
               sdf_src_s, levels=[0], colors="#555555", linewidths=0.8)
    frame_slice(ax, inside_s, grid)
    badge(ax, 3, "seeds", f"inside voxels next to the outside take the nearest face's label\n"
                          f"(slice x = {x_value:.2f}; grey = still unlabelled)")

    ax = axes[1, 0]
    show_slice(ax, label_image(final_part_s, inside_s), grid, cmap=label_cmap, vmin=-0.5, vmax=args.K + 0.5)
    frame_slice(ax, inside_s, grid)
    badge(ax, 4, "fill the inside", "each voxel: label of the nearest seed along paths inside the shape\n"
                                    "(geodesic Dijkstra), then light smoothing")

    ax = axes[1, 1]
    zz, yy = np.meshgrid(np.arange(sdf_part_s.shape[1]) * grid["voxel_size"] + grid["lo"],
                         np.arange(sdf_part_s.shape[0]) * grid["voxel_size"] + grid["lo"])
    limit = 0.35
    show_slice(ax, np.clip(sdf_part_s, -limit, limit), grid, cmap="RdBu", vmin=-limit, vmax=limit, alpha=0.55)
    ax.contour(zz, yy, sdf_src_s, levels=[0], colors="#777777", linewidths=0.8, linestyles="--")
    ax.contour(zz, yy, sdf_part_s, levels=[0], colors="black", linewidths=1.6)
    cut_img = np.where(cut_s, 1.0, np.nan)
    show_slice(ax, cut_img, grid, cmap=ListedColormap([CUT_COLOR]), vmin=0, vmax=1)
    ax.plot([], [], color="black", lw=1.6, label="part surface (SDF = 0)")
    ax.plot([], [], color="#777777", lw=0.8, ls="--", label="whole shape")
    ax.plot([], [], color=CUT_COLOR, lw=5, label="cut face (don't care)")
    frame_slice(ax, inside_s, grid)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True, framealpha=0.85)
    badge(ax, 5, "part SDF of one node", r"$\mathrm{sdf_{part}} = \max(\mathrm{sdf_{shape}},\ \mathrm{sdf_{region}})$"
                                         f"  (node {node_id}, red inside)")
    ax.add_patch(plt.Rectangle((0.985, 0.97), -0.035, -0.035, transform=ax.transAxes, color=palette[node_part],
                               clip_on=False))

    ax = axes[1, 2]
    ax.imshow(renders[2])
    badge(ax, 6, "part SDFs for every node", f"marching-cubes meshes of the {args.K}-part cut (exploded)")

    # flow arrows between neighbouring panels in each row
    for row in range(2):
        for col in range(2):
            a, b = axes[row, col].get_position(), axes[row, col + 1].get_position()
            y = (a.y0 + a.y1) / 2
            fig.patches.append(matplotlib.patches.FancyArrowPatch(
                (a.x1 - 0.005, y), (b.x0 + 0.005, y), transform=fig.transFigure, arrowstyle="-|>",
                mutation_scale=22, color="#888888", lw=2))

    fig.savefig(out, dpi=150)
    print(out, f"slice x index {slice_index} (x = {x_value:.3f}), node {node_id}")


if __name__ == "__main__":
    main()
