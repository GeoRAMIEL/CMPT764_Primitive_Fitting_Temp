"""Draw PartField's hierarchical part tree (part_sdf output) as a classic top-down tree diagram:
every node is a thumbnail of the shape with that node's part coloured (the rest pale grey for
context), joined to its children by elbow edges. Our code.

Usage:
  python tools/render_part_tree.py outputs/partfield_sdf/dog dog_tree.png
  python tools/render_part_tree.py outputs/partfield_sdf/dog dog_tree.png --cut 8
  python tools/render_part_tree.py outputs/partfield_sdf/dog dog_tree.png --run outputs/sh_fitting/dog_L4_refine

Options:
  --cut K        outline the K nodes of PartField's K-part cut (tree.json "cuts").
  --run DIR      outline the nodes an sh_fitting run kept as primitives (summary.json "nodes").
                 Nodes that run split further by plane cuts (below the PartField leaves) are
                 marked "+n plane-cut pieces".
  --part_only    thumbnails show only the part (its faces), not the whole shape. By default the
                 shape is drawn in grey and the part on top of it (x-ray), so parts hidden behind
                 the rest of the shape stay visible.
  --max_depth D  draw only the top D levels; deeper subtrees are folded into their node.
  --view AZ EL   camera azimuth / elevation in degrees (default 120 20).
"""
import argparse
import functools
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import moderngl  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import render_compare as rc  # noqa: E402

CONTEXT = (0.88, 0.88, 0.90)
ROW = 1.6     # vertical distance between tree levels (thumbnail cell = 1)
HALF = 0.45   # half size of a thumbnail
LABEL = 0.30  # space under a thumbnail for its two-line label
TAB = [matplotlib.colormaps["tab20"](i)[:3] for i in list(range(0, 20, 2)) + list(range(1, 20, 2))
       if i not in (14, 15)]  # tab20's two greys would vanish against the grey context


class Thumbs:
    def __init__(self, res, view, dist=4.0):
        self.res, self.view, self.dist = res, view, dist
        self.ctx = moderngl.create_standalone_context(backend="egl")
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.prog = self.ctx.program(vertex_shader=rc.VERT, fragment_shader=rc.FRAG)

    def _one(self, mesh, face_colors):
        tri = mesh.vertices[mesh.faces].reshape(-1, 3)
        nrm = np.repeat(mesh.face_normals, 3, axis=0)
        col = np.repeat(face_colors, 3, axis=0)
        buf = np.hstack([tri, nrm, col]).astype("f4")
        mvp, light = rc.camera(*self.view, dist=self.dist)
        self.prog["mvp"].write(mvp.T.astype("f4").tobytes())
        self.prog["light"].value = tuple(light)
        vbo = self.ctx.buffer(buf.tobytes())
        vao = self.ctx.vertex_array(self.prog, [(vbo, "3f 3f 3f", "in_pos", "in_nrm", "in_col")])
        fbo = self.ctx.simple_framebuffer((self.res, self.res), components=4)
        fbo.use()
        fbo.clear(1.0, 1.0, 1.0, 0.0)
        vao.render()
        img = Image.frombytes("RGBA", (self.res, self.res), fbo.read(components=4)).transpose(Image.FLIP_TOP_BOTTOM)
        vbo.release(); vao.release(); fbo.release()
        return np.array(img)

    def __call__(self, layers):
        """layers: list of (mesh, [F,3] face colours). Each layer is rendered on its own and pasted
        over the previous ones (x-ray), so a part hidden behind the rest of the shape stays visible
        while still occluding itself correctly."""
        out = None
        for mesh, fc in layers:
            if len(mesh.faces) == 0:
                continue
            img = self._one(mesh, fc)
            if out is None:
                out = img
            else:
                m = img[..., 3] > 0
                out[m] = img[m]
        return out


def run_nodes(run_dir):
    """PartField node ids an sh_fitting run kept, and how many plane-cut pieces each became."""
    s = json.load(open(Path(run_dir) / "summary.json"))
    parent = {c: p for p, ch in s["report"].get("splits", {}).items() for c in ch}
    parent = {int(c): int(p) for c, p in parent.items()}
    kept = {}
    for n in s["nodes"]:
        n = int(n)
        while n >= 1000:              # virtual (plane-cut) node -> its PartField ancestor
            n = parent[n]
        kept[n] = kept.get(n, 0) + 1
    return kept, f"{s['shape']} {s['args']['tag']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("out")
    ap.add_argument("--cut", type=int, default=None)
    ap.add_argument("--run", default=None)
    ap.add_argument("--part_only", action="store_true")
    ap.add_argument("--max_depth", type=int, default=None)
    ap.add_argument("--view", type=float, nargs=2, default=(120, 20))
    ap.add_argument("--res", type=int, default=320)
    ap.add_argument("--dpi", type=int, default=110)
    a = ap.parse_args()

    d = Path(a.dir)
    tree = json.load(open(d / "tree.json"))
    N = {n["id"]: n for n in tree["nodes"]}
    root = tree["root"]
    mesh = trimesh.load(d / "mesh_used.ply", process=False)
    leaf = np.load(d / "leaf_face_labels.npy")
    vol_root = N[root]["volume"]

    depth = {root: 0}
    order = [root]
    for nid in order:
        for c in N[nid]["children"]:
            depth[c] = depth[nid] + 1
            order.append(c)

    def kids(nid):
        if a.max_depth is not None and depth[nid] >= a.max_depth:
            return []
        return N[nid]["children"]

    # tidy layout: leaves left to right in traversal order, parents centred over their children
    x, nxt = {}, [0.0]

    def place(nid):
        ch = kids(nid)
        if not ch:
            x[nid] = nxt[0]
            nxt[0] += 1.0
            return
        for c in ch:
            place(c)
        x[nid] = 0.5 * (x[ch[0]] + x[ch[-1]])

    place(root)
    shown = list(x)
    y = {n: -float(depth[n]) * ROW for n in shown}

    # one distinct colour per node, assigned level by level
    color = {}
    for i, nid in enumerate(sorted(shown, key=lambda n: (depth[n], x[n]))):
        color[nid] = TAB[i % len(TAB)]

    highlight, note = {}, None
    if a.cut is not None:
        for n in tree["cuts"][str(a.cut)]:
            highlight[n] = ""
        note = f"outlined: PartField's {a.cut}-part cut"
    if a.run is not None:
        kept, name = run_nodes(a.run)
        for n, k in kept.items():
            highlight[n] = f"+{k} plane-cut pieces" if k > 1 else ""
        note = f"outlined: the {sum(kept.values())} primitives of sh_fitting run {name}"
        missing = [n for n in kept if n not in x]
        if missing:
            print(f"warning: kept nodes {missing} are below --max_depth and not drawn")

    th = Thumbs(a.res, tuple(a.view))
    imgs = {}
    for nid in shown:
        inside = np.isin(leaf, N[nid]["leaf_ids"])
        part = mesh.submesh([np.nonzero(inside)[0]], append=True) if inside.any() else trimesh.Trimesh()
        layers = [] if a.part_only else [(mesh, np.tile(CONTEXT, (len(mesh.faces), 1)))]
        layers.append((part, np.tile(color[nid], (len(part.faces), 1))))
        imgs[nid] = th(layers)

    # crop all thumbnails with one common box so sizes stay comparable across nodes
    alpha = np.stack([im[..., 3] > 0 for im in imgs.values()]).any(0)
    ys, xs = np.nonzero(alpha)
    s = max(ys.max() - ys.min(), xs.max() - xs.min()) + 8
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    y0, x0 = max(cy - s // 2, 0), max(cx - s // 2, 0)
    imgs = {k: v[y0:y0 + s, x0:x0 + s] for k, v in imgs.items()}

    n_cols = nxt[0]
    ymin = min(y.values())
    W = max(6.0, 1.15 * n_cols + 0.6)
    H = max(4.0, 1.15 * (-ymin + ROW) + 1.0)
    fig, ax = plt.subplots(figsize=(W, H))
    half = HALF
    for nid in shown:  # elbow edges: down from parent, across, down to child
        ch = kids(nid)
        if not ch:
            continue
        top = y[nid] - half - LABEL                  # below the parent's label
        ym = 0.5 * (top + max(y[c] for c in ch) + half + 0.08)
        ax.plot([x[nid], x[nid]], [top, ym], color="0.45", lw=1.2, zorder=1)
        ax.plot([x[ch[0]], x[ch[-1]]], [ym, ym], color="0.45", lw=1.2, zorder=1)
        for c in ch:
            ax.plot([x[c], x[c]], [ym, y[c] + half + 0.06], color="0.45", lw=1.2, zorder=1)
    for nid in shown:
        ax.imshow(imgs[nid], extent=(x[nid] - half, x[nid] + half, y[nid] - half, y[nid] + half), zorder=2)
        n = N[nid]
        folded = a.max_depth is not None and depth[nid] >= a.max_depth and n["children"]
        label = f"#{nid}  {100 * n['volume'] / vol_root:.0f}%"
        if len(n["leaf_ids"]) > 1:
            label += f"\n{len(n['leaf_ids'])} leaves" + (" (folded)" if folded else "")
        ax.text(x[nid], y[nid] - half - 0.06, label, ha="center", va="top", fontsize=7.5, color="0.2", zorder=3)
        if nid in highlight:
            ax.add_patch(plt.Rectangle((x[nid] - half - 0.02, y[nid] - half - 0.02), 2 * half + 0.04, 2 * half + 0.04, fill=False,
                                       ec=(0.85, 0.15, 0.15), lw=2.2, zorder=4))
            if highlight[nid]:
                ax.text(x[nid], y[nid] + half + 0.03, highlight[nid], ha="center", va="bottom", fontsize=7,
                        color=(0.75, 0.1, 0.1), zorder=4)
    ax.set_xlim(-0.7, n_cols - 0.3)
    ax.set_ylim(ymin - half - LABEL - 0.1, half + 0.3)
    ax.set_aspect("equal")
    ax.axis("off")
    title = (f"PartField part tree: {d.name}  ({len(N)} nodes, {tree['K']} leaves; "
             f"label = node id, share of the shape's volume)")
    if note:
        title += f"\n{note}"
    ax.set_title(title, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(a.out, dpi=a.dpi)
    print(f"saved {a.out}: {len(shown)} nodes drawn")


if __name__ == "__main__":
    main()
