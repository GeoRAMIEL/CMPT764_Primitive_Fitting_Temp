"""Pipeline overview figure (our code): reruns the L4 pipeline on one shape with snapshots at every
stage and renders them into one figure, segmentation -> targets -> per-part fit -> adaptive split ->
joint refinement -> evaluation.

Usage: python tools/pipeline_figure.py [--shape dog] [--out outputs/sh_fitting/figures]

Rendering reuses the shaders/camera of tools/render_compare.py (project tool, unchanged).
The split snapshots are taken by wrapping sh_prim.split.fit_parts; nothing in sh_prim is changed.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import moderngl  # noqa: E402
import numpy as np  # noqa: E402
import torch as th  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402
from PIL import Image  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import render_compare as rc  # noqa: E402
import sh_prim.split as split_mod  # noqa: E402
from sh_prim.segment_adapter import load_shape, PartFieldTree  # noqa: E402
from sh_prim.targets import ResFitSampling  # noqa: E402
from sh_prim.fit import fixed_degree_config, fit_parts, FitConfig  # noqa: E402
from sh_prim.init import init_from_parts  # noqa: E402
from sh_prim.eval import eval_union  # noqa: E402

PALETTE = np.array([
    (0.30, 0.47, 0.85), (0.93, 0.55, 0.20), (0.35, 0.70, 0.35), (0.85, 0.30, 0.35), (0.60, 0.45, 0.80),
    (0.55, 0.38, 0.30), (0.90, 0.55, 0.75), (0.55, 0.55, 0.55), (0.75, 0.75, 0.25), (0.25, 0.75, 0.80),
    (0.20, 0.35, 0.55), (0.95, 0.80, 0.45), (0.50, 0.25, 0.45), (0.45, 0.60, 0.20), (0.95, 0.65, 0.60),
    (0.40, 0.80, 0.60), (0.80, 0.20, 0.60), (0.65, 0.65, 0.90), (0.35, 0.35, 0.20), (0.70, 0.90, 0.90),
    (0.90, 0.40, 0.10), (0.15, 0.55, 0.40), (0.60, 0.15, 0.15), (0.45, 0.45, 0.75)])
GRAY, BLUE = (0.72, 0.72, 0.74), (0.55, 0.65, 0.85)
OK, BAD = (0.40, 0.72, 0.45), (0.88, 0.35, 0.33)


class Renderer:
    def __init__(self, res=640, view=(120, 20), dist=3.6):
        self.res, self.view, self.dist = res, view, dist
        self.ctx = moderngl.create_standalone_context(backend="egl")
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.prog = self.ctx.program(vertex_shader=rc.VERT, fragment_shader=rc.FRAG)

    def __call__(self, meshes, colors, face_colors=None, view=None):
        """colors: one RGB per mesh; face_colors: optional list of [F,3] arrays overriding them."""
        chunks = []
        for i, (m, c) in enumerate(zip(meshes, colors)):
            tri = m.vertices[m.faces].reshape(-1, 3)
            nrm = np.repeat(m.face_normals, 3, axis=0)
            col = (np.repeat(face_colors[i], 3, axis=0) if face_colors is not None and face_colors[i] is not None
                   else np.tile(c, (len(tri), 1)))
            chunks.append(np.hstack([tri, nrm, col]))
        buf = np.vstack(chunks).astype("f4")
        az, el = view or self.view
        mvp, light = rc.camera(az, el, dist=self.dist)
        self.prog["mvp"].write(mvp.T.astype("f4").tobytes())
        self.prog["light"].value = tuple(light)
        vbo = self.ctx.buffer(buf.tobytes())
        vao = self.ctx.vertex_array(self.prog, [(vbo, "3f 3f 3f", "in_pos", "in_nrm", "in_col")])
        fbo = self.ctx.simple_framebuffer((self.res, self.res), components=3)
        fbo.use()
        fbo.clear(1.0, 1.0, 1.0)
        vao.render()
        img = Image.frombytes("RGB", (self.res, self.res), fbo.read(components=3)).transpose(Image.FLIP_TOP_BOTTOM)
        vbo.release(); vao.release(); fbo.release()
        return np.asarray(img)


def prim_meshes(prims):
    return prims.explicit_meshes()


def face_part_colors(mesh, parts):
    cen = th.tensor(mesh.triangles_center, dtype=th.float32, device="cuda")
    m = parts.member(cen).cpu().numpy()                     # [K,F]
    lab = np.where(m.any(0), m.argmax(0), -1)
    col = PALETTE[lab % len(PALETTE)]
    col[lab < 0] = GRAY
    return col


def label_slice(shape, parts, k):
    """Mid slice of the part-SDF grid: part k's training labels (1 / 0 / -1) and all parts' labels."""
    R = shape.sdf_res
    inside = (shape.sdf_grid <= 0)
    ext = [int(inside.any(dim=tuple(j for j in range(3) if j != a)).sum()) for a in range(3)]
    ax = int(np.argmin(ext))                                 # thinnest axis -> side silhouette
    idx = int(inside.nonzero()[:, ax].float().median())
    sl = [slice(None)] * 3
    sl[ax] = idx
    pts = shape.sdf_grid_pts.reshape(R, R, R, 3)[tuple(sl)].reshape(-1, 3)
    ins = inside[tuple(sl)].reshape(-1)
    lab = parts.labels(pts, ins)[k].reshape(R, R).cpu().numpy()
    return lab, ax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="dog")
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs/sh_fitting/figures"))
    ap.add_argument("--view", type=float, nargs=2, default=(120, 20))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    th.manual_seed(0)
    obj = os.path.join(ROOT, f"reference_models_processed/{a.shape}/{a.shape}.obj")
    shape = load_shape(obj, ResFitSampling())
    tree = PartFieldTree(os.path.join(ROOT, f"outputs/partfield_sdf/{a.shape}"), shape)
    ren = Renderer(view=tuple(a.view))
    P = {}  # panel images

    # 1. input + segmentation
    P["input"] = ren([shape.mesh], [GRAY])
    for K in (2, 4, 8):
        parts = tree.parts(tree.cut(K))
        P[f"seg{K}"] = ren([shape.mesh], [GRAY], [face_part_colors(shape.mesh, parts)])
    parts8 = tree.parts(tree.cut(8))
    vols = [float((s <= 0).sum()) for s in parts8.sdf_grid]
    k_show = int(np.argsort(vols)[-2])                      # 2nd largest part: not the body
    P["labels"], _ = label_slice(shape, parts8, k_show)
    P["labels_color"] = PALETTE[k_show % len(PALETTE)]

    # 2. one primitive per part: PCA init, then the degree schedule (shown on the root = whole shape)
    root_parts = tree.parts([tree.root])
    init = init_from_parts(root_parts, L=a.L)
    P["init"] = ren(prim_meshes(init), [PALETTE[0]])
    full = fixed_degree_config(a.L, 250, verbose=False)
    deg_titles = []
    for n in range(1, len(full.stage_degrees) + 1):
        cfg = FitConfig(L=a.L, stage_degrees=full.stage_degrees[:n], stage_iters=full.stage_iters[:n], verbose=False)
        pr, info = fit_parts(init_from_parts(root_parts, L=a.L), root_parts, cfg)
        d = full.stage_degrees[n - 1]
        P[f"deg{n}"] = ren([shape.mesh] + prim_meshes(pr), [(0.85, 0.85, 0.87), PALETTE[0]])
        deg_titles.append(("affine (ellipsoid)" if d == 1 else f"degree ≤ {d}") + f"\npart IoU {info['train_iou']:.2f}"
                          if isinstance(info.get("train_iou"), float) else ("affine (ellipsoid)" if d == 1 else f"degree ≤ {d}"))

    # 3. adaptive split, snapshotting every round
    rounds = []
    orig_fit = split_mod.fit_parts

    def wrapped(prims, parts, cfg, mode="parts"):
        pr, info = orig_fit(prims, parts, cfg, mode)
        rounds.append(dict(nodes=list(parts.node_ids), prims=pr.subset(list(range(pr.n_prims)))))
        return pr, info

    logs = []

    def log(s):
        print(s, flush=True)
        logs.append(s)

    split_mod.fit_parts = wrapped
    cfg = fixed_degree_config(a.L, 250, verbose=False)
    prims, nodes, report = split_mod.adaptive_fit(tree, [tree.root], cfg, log=log)
    split_mod.fit_parts = orig_fit
    splits = report["splits"]
    fitted = report["all_fitted"]
    accepted_prims = []   # primitives accepted in earlier rounds, drawn faded
    for r in rounds:
        r_ok = [n not in splits for n in r["nodes"]]
        meshes = prim_meshes(r["prims"])
        cols = [OK if ok else BAD for ok in r_ok]
        faded = [(0.86, 0.86, 0.88)] * len(accepted_prims)
        r["img"] = ren(accepted_prims + meshes, faded + cols)
        r["n_split"] = sum(not ok for ok in r_ok)
        r["worst"] = min(fitted[n]["iou"] for n in r["nodes"])
        accepted_prims = accepted_prims + [m for m, ok in zip(meshes, r_ok) if ok]
    colors = [PALETTE[i % len(PALETTE)] for i in range(prims.n_prims)]
    P["split_final"] = ren(prim_meshes(prims), colors)

    # 4. joint refinement
    ev0, mesh0 = eval_union(prims, shape.mesh)
    parts = tree.parts(nodes)
    rcfg = FitConfig(L=a.L, stage_degrees=(a.L,), stage_iters=(200,), lr=0.002, occ_sharpness_start=15.0, occ_sharpness_end=15.0,
                     verbose=False)
    refined, _ = fit_parts(prims.subset(list(range(prims.n_prims))), parts, rcfg, mode="union")
    ev1, mesh1 = eval_union(refined, shape.mesh)
    P["before"] = ren([mesh0], [BLUE])
    P["after"] = ren([mesh1], [BLUE])
    P["refined_prims"] = ren(prim_meshes(refined), colors)

    # 5. evaluation: union mesh coloured by distance to the reference surface
    cen = th.tensor(np.asarray(mesh1.triangles_center), dtype=th.float32, device="cuda")
    d = shape.bvh.unsigned_distance(cen, return_uvw=False)[0].cpu().numpy()
    cmap = plt.get_cmap("magma_r")
    dmax = 0.05
    P["cd"] = ren([mesh1], [BLUE], [cmap(np.clip(d / dmax, 0, 1) * 0.85)[:, :3]])
    P["ref"] = ren([shape.mesh], [GRAY])

    # ---------- compose ----------
    for k in ("input", "seg2", "seg4", "seg8", "init", "split_final", "before", "after", "cd", "ref", "refined_prims"):
        Image.fromarray(P[k]).save(f"{a.out}/{a.shape}_panel_{k}.png")
    for i, r in enumerate(rounds):
        Image.fromarray(r["img"]).save(f"{a.out}/{a.shape}_panel_round{i}.png")

    def crop(img, pad=12):
        m = (img < 250).any(-1)
        ys, xs = np.nonzero(m)
        y0, y1, x0, x1 = max(ys.min() - pad, 0), ys.max() + pad, max(xs.min() - pad, 0), xs.max() + pad
        h, w = y1 - y0, x1 - x0
        s = max(h, w)  # square crop
        cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
        y0, x0 = max(cy - s // 2, 0), max(cx - s // 2, 0)
        return img[y0:y0 + s, x0:x0 + s]

    n_rounds = len(rounds)
    ncol = max(6, n_rounds)
    fig = plt.figure(figsize=(3.0 * ncol, 3.25 * 5 + 1.0))
    gs = fig.add_gridspec(5, ncol, hspace=0.55, wspace=0.08, top=0.925, bottom=0.02, left=0.06, right=0.995)
    fig.suptitle(f"SH star-domain primitive fitting pipeline (example: {a.shape}, L = {a.L})",
                 fontsize=20, fontweight="bold", y=0.985)
    row_names = ["① Segment", "② Fit one\nprimitive\nper part", "③ Adaptive\nsplit", "④ Joint\nrefine", "⑤ Evaluate"]
    axes = {}

    def panel(r, c, img, title, span=1, is_img=True):
        ax = fig.add_subplot(gs[r, c:c + span])
        if is_img:
            ax.imshow(crop(img))
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, fontsize=11.5)
        axes[(r, c)] = ax
        return ax

    def arrow(r, c0, c1):
        a0, a1 = axes[(r, c0)], axes[(r, c1)]
        p0 = a0.get_position(); p1 = a1.get_position()
        y = (p0.y0 + p0.y1) / 2
        fig.add_artist(FancyArrowPatch((p0.x1 - 0.004, y), (p1.x0 + 0.004, y), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=18, color="0.35", lw=1.5))

    # row 0: segmentation
    panel(0, 0, P["input"], "input mesh\n(normalized, SDF via cuBVH)")
    panel(0, 1, P["seg2"], "PartField hierarchy\ncut K = 2")
    panel(0, 2, P["seg4"], "cut K = 4")
    panel(0, 3, P["seg8"], "cut K = 8 (… down to leaves)")
    ax = panel(0, 4, None, "training labels for one part\n(mid slice)", span=2, is_img=False)
    lab = P["labels"]
    rgb = np.ones(lab.shape + (3,))
    rgb[lab == 1] = P["labels_color"]
    rgb[lab == -1] = (0.80, 0.80, 0.82)
    m = lab != 0
    ys, xs = np.nonzero(m)
    pad = 6
    rgb = np.rot90(rgb[max(ys.min() - pad, 0):ys.max() + pad, max(xs.min() - pad, 0):xs.max() + pad])
    ax.imshow(rgb, interpolation="nearest")
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("0.7")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=P["labels_color"]),
                       plt.Rectangle((0, 0), 1, 1, color=(0.80, 0.80, 0.82)),
                       plt.Rectangle((0, 0), 1, 1, fc="white", ec="0.5")],
              labels=["1: inside this part", "−1: inside another part (ignored)", "0: outside shape"],
              loc="lower center", bbox_to_anchor=(0.5, -0.32), fontsize=9, ncol=2, frameon=False)
    for c in range(3):
        arrow(0, c, c + 1)

    # row 1: one primitive
    panel(1, 0, P["init"], "PCA init\n(ellipsoid, c = 0)")
    for i in range(len(full.stage_degrees)):
        d = full.stage_degrees[i]
        panel(1, 1 + i, P[f"deg{i + 1}"], ("stage 1: affine only" if d == 1 else f"stage {i + 1}: unlock degree {d}")
              + "\n(250 its)")
    for c in range(len(full.stage_degrees)):
        arrow(1, c, c + 1)
    note = ("radius r(d) = exp(Σ c_lm Y_lm(d))\n"
            "SDF f(x) = ‖s⊙d‖·(ρ − r(d))\n\n"
            "loss: ResFit occupancy +\nsurface terms, masked by\nthe part labels\n\n"
            f"{9 + (a.L + 1) ** 2 - 4} floats / primitive at L = {a.L}")
    c_note = 1 + len(full.stage_degrees)
    if c_note < ncol:
        ax = panel(1, c_note, None, "", span=ncol - c_note, is_img=False)
        ax.text(0.0, 0.5, note, fontsize=10, va="center", family="DejaVu Sans")

    # row 2: rounds
    for i, r in enumerate(rounds[:ncol]):
        t = f"round {i}: {len(r['nodes'])} part{'s' if len(r['nodes']) > 1 else ''}"
        t += f"\n{r['n_split']} split" if r["n_split"] else "\nall accepted"
        panel(2, i, r["img"], t)
    for c in range(min(n_rounds, ncol) - 1):
        arrow(2, c, c + 1)

    # row 3: refine
    panel(3, 0, P["split_final"], f"after split: {prims.n_prims} primitives")
    panel(3, 1, P["before"], f"union before refine\nIoU {ev0['iou@128']:.3f}  CD {ev0['CD_AVG@2048']:.3f}")
    panel(3, 2, P["refined_prims"], "joint refine: min-union vs\nwhole shape, 200 its, lr 0.002")
    panel(3, 3, P["after"], f"union after refine\nIoU {ev1['iou@128']:.3f}  CD {ev1['CD_AVG@2048']:.3f}")
    for c in range(3):
        arrow(3, c, c + 1)
    ax = panel(3, 4, None, "", span=ncol - 4, is_img=False)
    ax.text(0.02, 0.5, "Split: each part fitted alone (masked),\nseams loose. Refine: all primitives\n"
            "against the whole shape at once,\nprimitive count unchanged.", fontsize=10.5, va="center")

    # row 4: evaluation
    panel(4, 0, P["ref"], "reference")
    panel(4, 1, P["after"], "prediction (FlexiCubes\nmesh of the 128³ union)")
    axc = panel(4, 2, P["cd"], f"distance to reference\n(0 → ≥ {dmax})")
    ax = panel(4, 3, None, "", span=ncol - 3, is_img=False)
    txt = (f"SuperFit's eval_shape metrics (same helpers):\n"
           f"  IoU@128          {ev1['iou@128']:.3f}\n"
           f"  BiSurfIoU        {ev1['bi_directional_surface_iou']:.3f}\n"
           f"  Chamfer (×100)   {ev1['CD_AVG@2048']:.3f}\n"
           f"  #primitives      {ev1['n_prims']}   ({ev1['n_floats']} floats)\n"
           f"  overlap          {ev1['overlap_amount']:.3f}")
    ax.text(0.02, 0.5, txt, fontsize=11, va="center", family="DejaVu Sans Mono")
    sm = matplotlib.cm.ScalarMappable(cmap=matplotlib.colors.ListedColormap(cmap(np.linspace(0, 0.85, 256))),
                                      norm=matplotlib.colors.Normalize(0, dmax))
    cb = fig.colorbar(sm, ax=axc, fraction=0.04, pad=0.01)
    cb.ax.tick_params(labelsize=8)

    for r, name in enumerate(row_names):
        p = axes[(r, 0)].get_position()
        fig.text(0.008, (p.y0 + p.y1) / 2, name, fontsize=13, fontweight="bold", va="center", ha="left")
    # legend for split colours
    p = axes[(2, 0)].get_position()
    fig.text(0.06, p.y0 - 0.012, "green = accepted (part IoU ≥ 0.8 and surface coverage ≥ 0.95), "
             "red = split into children (PartField, or a 2-means plane cut below the leaves), "
             "faded = accepted earlier", fontsize=10, color="0.25")

    out = f"{a.out}/{a.shape}_pipeline.png"
    fig.savefig(out, dpi=110)
    print("saved", out)
    print("before refine", {k: ev0[k] for k in ("iou@128", "CD_AVG@2048")}, "after", {k: ev1[k] for k in ("iou@128", "CD_AVG@2048", "n_prims")})


if __name__ == "__main__":
    main()
