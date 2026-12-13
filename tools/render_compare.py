"""Render a reference mesh next to a fitted primitive assembly from several views.

Usage: python tools/render_compare.py <reference.obj> <fit_dir> <out.png>

<fit_dir> holds primitive_*.obj and full_mesh.obj (SuperFit's --save_mesh output).
Rows: reference, individual primitives, smooth-union assembly (what SuperFit actually outputs).
SuperFit writes meshes in its normalized frame (bbox centred, longest side scaled to
[-0.9, 0.9]), so the reference is normalized the same way before rendering.
"""
import sys
from pathlib import Path

import distinctipy
import moderngl
import numpy as np
import trimesh
from PIL import Image

RES = 512
VIEWS = [(30, 20), (120, 20), (210, 20), (0, 75)]  # (azimuth, elevation) in degrees

VERT = """
#version 330
uniform mat4 mvp;
in vec3 in_pos; in vec3 in_nrm; in vec3 in_col;
out vec3 nrm; out vec3 col;
void main() { gl_Position = mvp * vec4(in_pos, 1.0); nrm = in_nrm; col = in_col; }
"""
FRAG = """
#version 330
uniform vec3 light;
in vec3 nrm; in vec3 col;
out vec4 frag;
void main() {
    float d = abs(dot(normalize(nrm), light));   // two-sided: soups have no consistent winding
    frag = vec4(col * (0.35 + 0.65 * d), 1.0);
}
"""


def normalize_like_superfit(mesh, margin=0.9):
    bmin, bmax = mesh.bounds
    mesh.apply_translation(-0.5 * (bmin + bmax))
    mesh.apply_scale(2 * margin / (bmax - bmin).max())
    return mesh


def camera(azim, elev, dist=3.2, fov=35.0):
    a, e = np.radians(azim), np.radians(elev)
    eye = dist * np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])
    f = -eye / np.linalg.norm(eye)
    r = np.cross(f, [0, 1, 0]); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    view = np.eye(4)
    view[0, :3], view[1, :3], view[2, :3] = r, u, -f
    view[:3, 3] = -view[:3, :3] @ eye
    t = 1 / np.tan(np.radians(fov) / 2)
    n, fa = 0.1, 10.0
    proj = np.array([[t, 0, 0, 0], [0, t, 0, 0],
                     [0, 0, (fa + n) / (n - fa), 2 * fa * n / (n - fa)], [0, 0, -1, 0]])
    return proj @ view, -f


def flat_buffer(meshes, colors):
    """Per-face (flat-shaded) vertex buffer: position, face normal, colour."""
    chunks = []
    for m, c in zip(meshes, colors):
        tri = m.vertices[m.faces].reshape(-1, 3)
        nrm = np.repeat(m.face_normals, 3, axis=0)
        col = np.tile(c, (len(tri), 1))
        chunks.append(np.hstack([tri, nrm, col]))
    return np.vstack(chunks).astype("f4")


def render(ctx, prog, buf, azim, elev):
    mvp, light = camera(azim, elev)
    prog["mvp"].write(mvp.T.astype("f4").tobytes())
    prog["light"].value = tuple(light)
    vbo = ctx.buffer(buf.tobytes())
    vao = ctx.vertex_array(prog, [(vbo, "3f 3f 3f", "in_pos", "in_nrm", "in_col")])
    fbo = ctx.simple_framebuffer((RES, RES), components=3)
    fbo.use()
    fbo.clear(1.0, 1.0, 1.0)
    vao.render()
    img = Image.frombytes("RGB", (RES, RES), fbo.read(components=3)).transpose(Image.FLIP_TOP_BOTTOM)
    vbo.release(); vao.release(); fbo.release()
    return img


def main(ref_path, fit_dir, out_path):
    ref = normalize_like_superfit(trimesh.load(ref_path, force="mesh", process=False))
    prims = [trimesh.load(p, force="mesh") for p in sorted(Path(fit_dir).glob("primitive_*.obj"),
                                                          key=lambda p: int(p.stem.split("_")[1]))]
    rows = [flat_buffer([ref], [(0.7, 0.7, 0.72)]),
            flat_buffer(prims, distinctipy.get_colors(len(prims), rng=0, pastel_factor=0.3)),
            flat_buffer([trimesh.load(Path(fit_dir) / "full_mesh.obj", force="mesh")], [(0.55, 0.65, 0.85)])]

    ctx = moderngl.create_standalone_context(backend="egl")
    ctx.enable(moderngl.DEPTH_TEST)
    prog = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)

    sheet = Image.new("RGB", (RES * len(VIEWS), RES * len(rows)), "white")
    for i, buf in enumerate(rows):
        for j, (az, el) in enumerate(VIEWS):
            sheet.paste(render(ctx, prog, buf, az, el), (j * RES, i * RES))
    sheet.save(out_path)
    print(f"{out_path}: {len(prims)} primitives")


if __name__ == "__main__":
    main(*sys.argv[1:4])
