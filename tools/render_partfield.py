"""Render a partfield_sdf output folder: surface segmentation at several K, and the
marching-cubes meshes of the part SDFs for one tree cut (exploded view).

Usage: python tools/render_partfield.py <out/shape_dir> <out.png> [--K 4 8 12 20] [--parts_K 8]
"""
import argparse
import json
import sys
from pathlib import Path

import moderngl
import numpy as np
import trimesh
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
import functools  # noqa: E402
import render_compare as rc  # noqa: E402
from render_compare import VERT, FRAG, VIEWS, RES, render  # noqa: E402

rc.camera = functools.partial(rc.camera, dist=4.0)  # pull back: world-frame shapes reach |x|~1


def face_buffer(meshes, face_colors):
    chunks = []
    for m, fc in zip(meshes, face_colors):
        tri = m.vertices[m.faces].reshape(-1, 3)
        nrm = np.repeat(m.face_normals, 3, axis=0)
        col = np.repeat(np.asarray(fc, np.float64).reshape(-1, 3), 3, axis=0)
        if len(col) == 3:
            col = np.tile(fc, (len(tri), 1))
        chunks.append(np.hstack([tri, nrm, col]))
    return np.vstack(chunks).astype("f4")


def pal(n):
    import matplotlib
    cmap = matplotlib.colormaps["tab20"]
    return np.array([cmap(i % 20)[:3] for i in range(n)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir"); p.add_argument("out")
    p.add_argument("--K", type=int, nargs="*", default=[4, 8, 12, 20])
    p.add_argument("--parts_K", type=int, nargs="*", default=[8])
    p.add_argument("--explode", type=float, default=0.35)
    a = p.parse_args()
    d = Path(a.dir)
    tree = json.load(open(d / "tree.json"))
    K = tree["K"]
    mesh = trimesh.load(d / "mesh_used.ply", process=False)
    leaf = np.load(d / "leaf_face_labels.npy")
    colors = pal(2 * K)
    rows, labels = [], []
    for k in a.K:
        if k > K:
            continue
        l2n = np.zeros(K, int)
        for j, nid in enumerate(tree["cuts"][str(k)]):
            l2n[tree["nodes"][nid]["leaf_ids"]] = j
        rows.append(face_buffer([mesh], [colors[l2n[leaf]]])); labels.append(f"surface K={k}")
    for k in a.parts_K:
        if k > K:
            continue
        ms, cs = [], []
        center = mesh.vertices.mean(0)
        for j, nid in enumerate(tree["cuts"][str(k)]):
            f = d / "parts" / f"node_{nid:02d}.obj"
            if not f.exists():
                continue
            m = trimesh.load(f, process=False)
            off = (m.vertices.mean(0) - center) * a.explode
            m.vertices = m.vertices + off
            ms.append(m); cs.append(colors[j])
        rows.append(face_buffer(ms, cs)); labels.append(f"part SDF meshes K={k} (exploded)")

    ctx = moderngl.create_standalone_context(backend="egl")
    ctx.enable(moderngl.DEPTH_TEST)
    prog = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
    sheet = Image.new("RGB", (RES * len(VIEWS), RES * len(rows)), "white")
    for i, buf in enumerate(rows):
        for j, (az, el) in enumerate(VIEWS):
            sheet.paste(render(ctx, prog, buf, az, el), (j * RES, i * RES))
        ImageDraw.Draw(sheet).text((8, i * RES + 8), f"{d.name}: {labels[i]}", fill=(0, 0, 0))
    sheet = sheet.resize((sheet.width // 2, sheet.height // 2))
    sheet.save(a.out)
    print(a.out)


if __name__ == "__main__":
    main()
