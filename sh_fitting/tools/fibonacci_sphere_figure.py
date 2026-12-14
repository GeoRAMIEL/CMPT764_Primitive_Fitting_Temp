"""Figure of the 642-point Fibonacci sphere used for `sample_pred_surface` (PRED_SURFACE_SPHERE_VERTICES).

Left:  the generating spiral. Point i sits at height z_i = 1 - 2 (i + 0.5) / n and azimuth i * golden angle
       (~137.5 deg), so all points lie on one continuous spiral from pole to pole (~245 turns for n = 642).
Right: the spirals the eye sees. Each point is linked to its nearest neighbours; the index offset of a link
       is a Fibonacci number, and links with the same offset form one family of spiral arms.
Only the hemisphere facing the viewer is drawn.

Run: python tools/fibonacci_sphere_figure.py [--n 642] [--out outputs/sh_fitting/figures]
"""
import argparse
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
ROOT = os.path.dirname(os.path.dirname(HERE))
from sh_prim.sh_basis import fibonacci_sphere  # noqa: E402

GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))   # same angle as fibonacci_sphere, ~137.5 deg
ELEVATION_DEG = 28.0                              # viewing elevation above the equator
NEIGHBOURS_PER_POINT = 4


def view_rotation(elevation_deg):
    """World -> view rotation [3,3]: view axes (screen x, screen y, depth toward the viewer)."""
    e = math.radians(elevation_deg)
    # look along -y toward the origin, tilted so the north pole leans toward the viewer
    return np.array([[1.0, 0.0, 0.0],
                     [0.0, math.sin(e), math.cos(e)],
                     [0.0, -math.cos(e), math.sin(e)]])


def spiral_curve(n_points, samples_per_point=60):
    """Continuous generating spiral through the Fibonacci points: Cartesian (x, y, z) on the unit sphere."""
    index = np.linspace(0.0, n_points - 1.0, (n_points - 1) * samples_per_point + 1)
    z = 1.0 - 2.0 * (index + 0.5) / n_points
    radius_xy = np.sqrt(np.clip(1.0 - z * z, 0.0, None))
    azimuth = index * GOLDEN_ANGLE
    return np.stack([radius_xy * np.cos(azimuth), radius_xy * np.sin(azimuth), z], -1), index


def front_segments(points_view, values=None):
    """Consecutive polyline segments [M,2,2] (screen x, y) whose both ends face the viewer."""
    keep = (points_view[:-1, 2] > 0) & (points_view[1:, 2] > 0)
    segments = np.stack([points_view[:-1, :2], points_view[1:, :2]], 1)[keep]
    return segments if values is None else (segments, values[:-1][keep])


def draw_steel_ball(ax):
    """Shaded disk: a brushed-steel ball, lit from the upper left."""
    res = 600
    u = np.linspace(-1, 1, res)
    X, Y = np.meshgrid(u, u)
    inside = X ** 2 + Y ** 2 <= 1
    Z = np.sqrt(np.clip(1 - X ** 2 - Y ** 2, 0, None))
    light = np.array([-0.45, 0.55, 0.70])
    light /= np.linalg.norm(light)
    diffuse = np.clip(X * light[0] + Y * light[1] + Z * light[2], 0, 1)
    reflect_z = 2 * diffuse * Z - light[2]                     # z of the reflected light direction
    specular = np.clip(reflect_z, 0, 1) ** 40
    shade = 0.30 + 0.55 * diffuse + 0.45 * specular
    image = np.ones((res, res, 4))
    image[..., :3] = np.clip(shade, 0, 1)[..., None] * np.array([0.86, 0.88, 0.92])
    image[..., 3] = inside.astype(float)
    ax.imshow(image, extent=(-1, 1, -1, 1), origin="lower", zorder=0, interpolation="bilinear")
    ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, lw=1.2, color="#4a4f57", zorder=5))


def setup_axes(ax, title):
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.08, 1.08)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=12, pad=8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=642)
    parser.add_argument("--out", default=os.path.join(ROOT, "outputs/sh_fitting/figures"))
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rotation = view_rotation(ELEVATION_DEG)
    # points: [n,3] Cartesian unit vectors (x, y, z), the same as SHPrimitives.sphere_mesh uses
    points = fibonacci_sphere(args.n).numpy()
    points_view = points @ rotation.T
    front = points_view[:, 2] > 0
    colormap = plt.get_cmap("viridis")

    fig, (ax_spiral, ax_arms) = plt.subplots(1, 2, figsize=(12, 6.4), facecolor="white")

    # ---- left: generating spiral ----
    curve, curve_index = spiral_curve(args.n)
    segments, segment_index = front_segments(curve @ rotation.T, curve_index)
    draw_steel_ball(ax_spiral)
    ax_spiral.add_collection(LineCollection(segments, colors=colormap(segment_index / args.n),
                                            linewidths=0.45, alpha=0.75, zorder=2))
    ax_spiral.scatter(points_view[front, 0], points_view[front, 1], s=7,
                      c=colormap(np.arange(args.n)[front] / args.n), edgecolors="#1d2127",
                      linewidths=0.3, zorder=3)
    turns = (args.n - 1) * GOLDEN_ANGLE / (2 * math.pi)
    setup_axes(ax_spiral, f"generating spiral: {args.n} points, one golden angle (137.5°) apart\n"
                          f"(~{turns:.0f} turns pole to pole; colour = point index)")

    # ---- right: visible spiral arms (nearest-neighbour links, coloured by index offset) ----
    _, neighbours = cKDTree(points).query(points, NEIGHBOURS_PER_POINT + 1)
    links = {}
    for i in range(args.n):
        for j in neighbours[i, 1:]:
            a, b = min(i, int(j)), max(i, int(j))
            links[(a, b)] = b - a
    offsets = sorted(set(links.values()), key=lambda o: -sum(v == o for v in links.values()))
    main_offsets = sorted(offsets[:5])
    palette = ["#d1495b", "#edae49", "#00798c", "#30638e", "#66a182"]
    draw_steel_ball(ax_arms)
    for offset, color in zip(main_offsets, palette):
        pairs = np.array([k for k, v in links.items() if v == offset])
        ends = points_view[pairs]                                   # [M,2,3]
        keep = (ends[:, 0, 2] > 0) & (ends[:, 1, 2] > 0)
        ax_arms.add_collection(LineCollection(ends[keep][:, :, :2], colors=color, linewidths=1.3,
                                              alpha=0.9, zorder=2, label=f"offset {offset}"))
    ax_arms.scatter(points_view[front, 0], points_view[front, 1], s=6, c="#1d2127", zorder=3)
    ax_arms.legend(loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=len(main_offsets), fontsize=9,
                   frameon=False, handlelength=1.5)
    setup_axes(ax_arms, "visible spirals: nearest-neighbour links\n"
                        "(index offsets are Fibonacci numbers)")

    fig.tight_layout()
    out_path = os.path.join(args.out, f"fibonacci_sphere_{args.n}.png")
    fig.savefig(out_path, dpi=200)
    print(out_path, "main offsets:", main_offsets)


if __name__ == "__main__":
    main()
