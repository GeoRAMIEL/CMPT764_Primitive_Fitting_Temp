"""Export sh_fitting runs of the five course shapes into the deck's bundled mesh data.

Writes, for each shape in RUN_DIR/<shape>/ (primitives.npz, full_mesh.obj, summary.json):
  assets/meshes/<shape>_sh_prims.json  fitted SH primitives (t, R, rot6d, s, c) + a surface check
  assets/meshes/<shape>_recon.json     the evaluated union mesh, decimated for the live 3D views
and then rebuilds assets/meshes/mesh_data.js, which bundles all JSON files for file://.
The input meshes (<shape>.json) are left as they are.

--extra KEY RUN_DIR exports one more fit (primitives only) as assets/meshes/KEY_sh_prims.json, e.g. the pot
with a 12-primitive budget for the tensions slide. Extra fits stay in the bundle when it is rebuilt.

Needs numpy, trimesh and fast-simplification (no torch: the SH basis is ported below).
  python deliverables/slides/tools/export_fit_assets.py outputs/sh_fitting/best_L4_refine_2026-12-15
  python deliverables/slides/tools/export_fit_assets.py --extra pot_max12 outputs/sh_fitting/pot_L4_refine_max12
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import trimesh

SHAPES = ["dog", "hand", "pot", "rod", "sofa"]
MESHES = Path(__file__).resolve().parent.parent / "assets" / "meshes"
RECON_TRIANGLES = 2200
RECON_AGGRESSION = 5  # fast-simplification default 7 doubles the error (faceted patches on the dog)
CHECK_DIRS = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [-2, 4, 1], [3, -4, -10]], float)
CHECK_DIRS /= np.linalg.norm(CHECK_DIRS, axis=1, keepdims=True)

FRAME = "SuperFit frame: bounding box centred, longest side scaled to [-0.9, 0.9] (same as meshes/{name}.json)"
MODEL = ("surface point = t + R * (s * d * r(d)), d = unit direction in the local frame, "
         "r(d) = exp(clamp(sum_i c[i] * Y[i + 4](d), -3, 3)); R is row-major 3x3; rot6d = first two columns of R")
BASIS = ("real orthonormal spherical harmonics, index(l, m) = l*l + l + m, no Condon-Shortley phase; "
         "Y(l,0) = K*Q, Y(l,+m) = sqrt(2)*K*Q*Re((x+iy)^m), Y(l,-m) = sqrt(2)*K*Q*Im((x+iy)^m), "
         "K = sqrt((2l+1)/(4*pi) * (l-m)!/(l+m)!), Q(m,m) = (2m-1)!!, Q(m+1,m) = (2m+1)*z*Q(m,m), "
         "Q(l,m) = ((2l-1)*z*Q(l-1,m) - (l+m-1)*Q(l-2,m))/(l-m); source sh_fitting/sh_prim/sh_basis.py")


def sh_basis(d, L):
    """numpy port of sh_fitting/sh_prim/sh_basis.py::sh_basis: [n, 3] unit vectors -> [n, (L+1)^2]."""
    x, y, z = d.T
    A, B = [np.ones_like(x)], [np.zeros_like(x)]
    for m in range(1, L + 1):
        A.append(A[-1] * x - B[-1] * y)
        B.append(A[-2] * y + B[-1] * x)
    out = [None] * (L + 1) ** 2
    for m in range(L + 1):
        q_prev2, q_prev = None, np.full_like(z, float(np.prod(np.arange(1, 2 * m, 2))) if m > 0 else 1.0)
        for l in range(m, L + 1):
            if l == m:
                q = q_prev
            elif l == m + 1:
                q = (2 * m + 1) * z * q_prev
            else:
                q = ((2 * l - 1) * z * q_prev - (l + m - 1) * q_prev2) / (l - m)
            if l > m:
                q_prev2, q_prev = q_prev, q
            K = math.sqrt((2 * l + 1) / (4 * math.pi) * math.factorial(l - m) / math.factorial(l + m))
            if m == 0:
                out[l * l + l] = K * q
            else:
                out[l * l + l + m] = math.sqrt(2.0) * K * q * A[m]
                out[l * l + l - m] = math.sqrt(2.0) * K * q * B[m]
    return np.stack(out, -1)


def r6(values, digits=6):
    return [round(float(v), digits) for v in np.ravel(values)]


def export_prims(name, run, summary):
    z = np.load(run / "primitives.npz")
    L = int(z["max_degree"])
    t, R, s, c = z["center"], z["rotation"], z["scale"], z["sh_coeffs"]
    Y = sh_basis(CHECK_DIRS, L)[:, 4:]                                    # degrees 2..L
    prims, surface = [], []
    for k in range(len(t)):
        radius = np.exp(np.clip(Y @ c[k], -3, 3))
        surface.append([r6(t[k] + R[k] @ (s[k] * d * rk), 5) for d, rk in zip(CHECK_DIRS, radius)])
        prims.append({"t": r6(t[k]), "R": r6(R[k]), "rot6d": r6(R[k][:, :2].T), "s": r6(s[k]), "c": r6(c[k])})
    ev, args = summary["evaluation"], summary["args"]
    method = (f"sh_fitting run.py --shape {name} --L {L} --refine (PartField part tree, adaptive split; "
              f"run {run.resolve().parent.name}/{run.resolve().name})")
    fit = {
        "command": f"--shape {name} --L {args['L']} --refine --iters {args['iters']} --max_prims {args['max_prims']} "
                   f"--threshold {args['threshold']} --cov_threshold {args['cov_threshold']} --refine_iters {args['refine_iters']}",
        "nPrims": int(ev["n_prims"]), "nFloats": int(ev["n_floats"]), "iou128": round(ev["iou@128"], 4),
        "biSurfaceIou": round(ev["bi_directional_surface_iou"], 4), "chamfer2048": round(ev["CD_AVG@2048"], 4),
        "overlap": round(ev["overlap_amount"], 4), "fitSeconds": round(summary["timing"]["total_fit_s"], 1),
    }
    return {
        "name": name, "frame": FRAME.format(name=name), "L": L,
        "coeffDegrees": [l for l in range(2, L + 1) for _ in range(2 * l + 1)],
        "model": MODEL, "basis": BASIS, "primitives": prims,
        "check": {"note": "surfacePoints[k][j] = surface point of primitive k along local direction dirs[j]",
                  "dirs": [r6(d) for d in CHECK_DIRS], "surfacePoints": surface},
        "fit": fit, "iou": fit["iou128"], "n_prims": fit["nPrims"], "method": method,
    }


def export_recon(name, run, prims):
    mesh = trimesh.load(run / "full_mesh.obj", force="mesh", process=True)
    mesh.merge_vertices()
    if len(mesh.faces) > RECON_TRIANGLES:
        mesh = mesh.simplify_quadric_decimation(face_count=RECON_TRIANGLES, aggression=RECON_AGGRESSION)
    mesh.remove_unreferenced_vertices()
    return {"name": f"{name}_recon", "vertices": r6(mesh.vertices, 4), "normals": r6(mesh.vertex_normals, 4),
            "indices": [int(i) for i in mesh.faces.ravel()], "iou": prims["iou"], "n_prims": prims["n_prims"],
            "method": prims["method"]}


def dump(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def write_bundle():
    keys = SHAPES + [f"{n}_sh_prims" for n in SHAPES] + [f"{n}_recon" for n in SHAPES]
    keys += sorted(p.stem for p in MESHES.glob("*_sh_prims.json") if p.stem not in keys)  # --extra fits
    lines = [
        f"// mesh_data.js: the {len(keys)} files of this folder (*.json) as one classic script, so the deck opens from file:// with no fetch.",
        "// Per course shape: <shape> (input mesh), <shape>_sh_prims (fitted SH primitives), <shape>_recon (union mesh of the fit).",
        "// Extra fits: <key>_sh_prims (see export_fit_assets.py --extra).",
        "// Generated from the .json files by deliverables/slides/tools/export_fit_assets.py; do not edit by hand.",
        "window.SLIDE_MESHES = {",
        *[f"  {k}: {dump(json.loads((MESHES / f'{k}.json').read_text()))}," for k in keys],
        "};",
    ]
    (MESHES / "mesh_data.js").write_text("\n".join(lines) + "\n")


def main(run_root):
    run_root = Path(run_root)
    for name in SHAPES:
        run = run_root / name
        summary = json.loads((run / "summary.json").read_text())
        prims = export_prims(name, run, summary)
        recon = export_recon(name, run, prims)
        (MESHES / f"{name}_sh_prims.json").write_text(dump(prims))
        (MESHES / f"{name}_recon.json").write_text(dump(recon))
        print(f"{name}: {prims['n_prims']} prims, IoU {prims['iou']}, recon {len(recon['indices']) // 3} triangles")
    write_bundle()


def extra(key, run):
    run = Path(run)
    summary = json.loads((run / "summary.json").read_text())
    prims = export_prims(summary["shape"], run, summary)
    prims["name"] = key
    (MESHES / f"{key}_sh_prims.json").write_text(dump(prims))
    print(f"{key}: {summary['shape']}, {prims['n_prims']} prims, IoU {prims['iou']}")
    write_bundle()


if __name__ == "__main__":
    if sys.argv[1] == "--extra":
        extra(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1])
