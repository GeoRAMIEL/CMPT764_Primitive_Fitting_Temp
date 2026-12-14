"""Introduction figures for the SH star-domain primitive, saved as three images:
  primitive_sh_basis_L{L}.png      SH basis pyramid (degrees 0..L; 0 and 1 greyed out as unused)
  primitive_params_L{L}.png        parameter count per primitive
  primitive_construction_L{L}.png  one example primitive, built step by step
                                   (unit sphere -> SH radius -> scale -> rotation + translation); a wide strip
                                   that fits a 16:9 slide

Everything is computed with the project's own code (sh_basis, SHPrimitives), so the lobes, the ordering
and the parameter count are exactly the ones the fitting uses.

Run: python tools/primitive_intro_figure.py [--L 4] [--seed 3] [--out outputs/sh_fitting/figures]
"""
import argparse
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
ROOT = os.path.dirname(os.path.dirname(HERE))
from sh_prim.sh_basis import sh_basis, n_coeffs  # noqa: E402
from sh_prim.sh_primitive import SHPrimitives, rot6d_to_matrix  # noqa: E402

POSITIVE_RGB = np.array([0.82, 0.29, 0.36])     # Y > 0 lobes
NEGATIVE_RGB = np.array([0.19, 0.39, 0.56])     # Y < 0 lobes
UNUSED_RGB = np.array([0.80, 0.80, 0.80])       # degrees 0 and 1 (not part of the model)
LIGHT = np.array([-0.4, -0.6, 0.7]) / np.linalg.norm([-0.4, -0.6, 0.7])
VIEW_ELEV, VIEW_AZIM = 22, -60
PARAM_COLORS = dict(center="#66a182", rotation="#edae49", scale="#8d6a9f")
DEGREE_COLORS = ["#d1495b", "#e07a5f", "#c06c84", "#9e4770", "#6c3a5c"]   # SH degrees 2, 3, 4, ...


def sphere_grid(n_theta=90, n_phi=180):
    """Lat-long grid of directions: [n_theta, n_phi, 3] Cartesian unit vectors (x, y, z); z is the polar axis."""
    theta = np.linspace(1e-3, math.pi - 1e-3, n_theta)
    phi = np.linspace(0, 2 * math.pi, n_phi)
    theta, phi = np.meshgrid(theta, phi, indexing="ij")
    return np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], -1)


def shaded(base_rgb, surface):
    """Per-vertex colours [H,W,3] -> Lambert-shaded RGBA for plot_surface(facecolors=...)."""
    du = np.gradient(surface, axis=0)
    dv = np.gradient(surface, axis=1)
    normals = np.cross(du, dv)
    norm = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = np.where(norm > 1e-12, normals / np.maximum(norm, 1e-12), 0.0)
    # orient outward (away from the surface's centroid)
    outward = surface - surface.reshape(-1, 3).mean(0)
    normals *= np.sign((normals * outward).sum(-1, keepdims=True) + 1e-12)
    lambert = np.clip((normals * LIGHT).sum(-1), 0, 1)[..., None]
    rgb = np.clip(base_rgb * (0.45 + 0.65 * lambert), 0, 1)
    return np.concatenate([rgb, np.ones(rgb.shape[:-1] + (1,))], -1)


def setup_3d(ax, limit, view_center=(0.0, 0.0, 0.0), zoom=1.0):
    ax.set_proj_type("ortho")
    ax.view_init(VIEW_ELEV, VIEW_AZIM)
    cx, cy, cz = view_center
    ax.set_xlim(cx - limit, cx + limit)
    ax.set_ylim(cy - limit, cy + limit)
    ax.set_zlim(cz - limit, cz + limit)
    ax.set_box_aspect((1, 1, 1), zoom=zoom)
    ax.set_axis_off()


def draw_arrow3d(ax, start, vector, color, label=None, lw=2.0):
    end = np.asarray(start) + np.asarray(vector)
    ax.plot(*zip(start, end), color=color, lw=lw, zorder=10)
    ax.scatter(*end, color=color, s=14, zorder=11)
    if label:
        ax.text(*(np.asarray(start) + 1.12 * np.asarray(vector)), label, color=color, fontsize=9,
                ha="center", va="center", zorder=12)


# ---------------------------------------------------------------------------------------------------------
def draw_sh_pyramid(fig, spec, max_degree):
    """Rows l = 0..L, columns m = -l..l; lobe radius |Y_lm(d)| (normalized), colour = sign."""
    n_cols = 2 * max_degree + 1
    grid = GridSpecFromSubplotSpec(max_degree + 1, n_cols + 1, subplot_spec=spec, wspace=0.0, hspace=0.0,
                                   width_ratios=[1.6] + [1] * n_cols)
    directions = sphere_grid(60, 120)
    values = sh_basis(torch.from_numpy(directions), max_degree).numpy()          # [60,120,(L+1)^2]
    for degree in range(max_degree + 1):
        used = degree >= 2
        label_ax = fig.add_subplot(grid[degree, 0])
        label_ax.axis("off")
        n_this = 2 * degree + 1
        label_ax.text(0.95, 0.5, f"l = {degree}\n{n_this} coeff{'s' if n_this > 1 else ''}"
                      + ("" if used else "\n(unused)"),
                      ha="right", va="center", fontsize=10, color="#222222" if used else "#9a9a9a",
                      fontweight="bold" if used else "normal", transform=label_ax.transAxes)
        for order in range(-degree, degree + 1):
            ax = fig.add_subplot(grid[degree, 1 + max_degree + order], projection="3d")
            y = values[..., degree * degree + degree + order]
            radius = np.abs(y) / np.abs(y).max()
            surface = directions * radius[..., None]
            if used:
                base = np.where((y >= 0)[..., None], POSITIVE_RGB, NEGATIVE_RGB)
            else:
                base = np.broadcast_to(UNUSED_RGB, y.shape + (3,))
            ax.plot_surface(*np.moveaxis(surface, -1, 0), facecolors=shaded(base, surface),
                            rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
            setup_3d(ax, 0.75)
            ax.text2D(0.5, 0.02, f"m={order}", transform=ax.transAxes, ha="center", va="bottom",
                      fontsize=7, color="#555555" if used else "#aaaaaa")


# ---------------------------------------------------------------------------------------------------------
def draw_parameter_count(ax, max_degree, n_params_code):
    ax.set_xlim(0, 1)
    ax.set_ylim(0.14, 1)   # content ends at ~0.15
    ax.axis("off")
    ax.text(0.0, 0.97, f"Parameters per primitive, L = {max_degree}", fontsize=14, fontweight="bold", va="top")

    segments = [("center t", 3, PARAM_COLORS["center"], "x, y, z"),
                ("rotation R", 3, PARAM_COLORS["rotation"], "3 DOF"),
                ("scale s", 3, PARAM_COLORS["scale"], "semi-axes")]
    for degree in range(2, max_degree + 1):
        segments.append((f"SH l={degree}", 2 * degree + 1, DEGREE_COLORS[(degree - 2) % len(DEGREE_COLORS)],
                         f"m = -{degree}..{degree}"))
    total = sum(n for _, n, _, _ in segments)
    assert total == n_params_code, (total, n_params_code)

    # stacked bar, one unit per parameter
    bar_left, bar_width, bar_y, bar_h = 0.0, 1.0, 0.66, 0.11
    unit = bar_width / total
    x = bar_left
    for name, count, color, note in segments:
        ax.add_patch(Rectangle((x, bar_y), count * unit, bar_h, facecolor=color, edgecolor="white", lw=2))
        for k in range(1, count):   # tick marks, one per parameter
            ax.plot([x + k * unit] * 2, [bar_y + 0.012, bar_y + bar_h - 0.012], color="white", lw=0.6, alpha=0.7)
        ax.text(x + count * unit / 2, bar_y + bar_h / 2, str(count), ha="center", va="center", fontsize=13,
                color="white", fontweight="bold")
        ax.text(x + count * unit / 2, bar_y + bar_h + 0.018, name, ha="center", va="bottom", fontsize=9.5)
        ax.text(x + count * unit / 2, bar_y - 0.02, note, ha="center", va="top", fontsize=8, color="#555555")
        x += count * unit
    # braces: affine frame / SH shape
    affine_end = 9 * unit
    for (x0, x1, text) in [(0.0, affine_end, "affine frame: 9  (an ellipsoid)"),
                           (affine_end, bar_width, f"SH shape, degrees 2..{max_degree}: {total - 9}")]:
        y = bar_y + bar_h + 0.085
        ax.plot([x0 + 0.004, x0 + 0.004, x1 - 0.004, x1 - 0.004], [y - 0.02, y, y, y - 0.02], color="#333333", lw=1)
        ax.text((x0 + x1) / 2, y + 0.012, text, ha="center", va="bottom", fontsize=10)

    lines = [
        r"$n_{\mathrm{params}}(L) \;=\; 3_{\,t} + 3_{\,R} + 3_{\,s}"
        r" + \sum_{l=2}^{L} (2l+1) \;=\; 9 + (L+1)^2 - 4$",
        rf"$L = {max_degree}:\quad 9 + {total - 9} = \mathbf{{{total}}}$",
    ]
    ax.text(0.0, 0.56, lines[0], fontsize=13, va="top")
    ax.text(0.0, 0.43, lines[1], fontsize=13, va="top")
    table = "   ".join(f"L={L}: {9 + n_coeffs(L) - 4}" for L in range(2, 6))
    ax.text(0.0, 0.34, table, fontsize=10, va="top", color="#333333", family="monospace")
    ax.text(0.0, 0.26, "Degrees 0 and 1 are left out: degree 0 (overall size) is covered by s, and degree 1\n"
                       "(a shift of the shape) by t.\n"
                       "Storage for optimization: R as 6 numbers (6D rotation, 3 DOF), s as log s (always > 0).\n"
                       "The count uses the 3 rotation DOF, as n_params_per_prim does.",
            fontsize=8.5, va="top", color="#555555")


# ---------------------------------------------------------------------------------------------------------
def example_primitive(max_degree, seed):
    generator = torch.Generator().manual_seed(seed)
    n_sh = n_coeffs(max_degree) - 4
    coeff_degree = torch.cat([torch.full((2 * l + 1,), float(l)) for l in range(2, max_degree + 1)])
    sh_coeffs = torch.randn(1, n_sh, generator=generator) * 0.55 / coeff_degree   # smaller at high degree
    rotation = rot6d_to_matrix(torch.randn(1, 6, generator=generator))
    scale = torch.tensor([[0.85, 0.55, 0.40]])
    center = torch.tensor([[1.30, 0.75, 0.45]])   # across the screen at the figure's view angle
    return SHPrimitives(center, rotation, scale, max_degree=max_degree, sh_coeffs=sh_coeffs)


def draw_construction(fig, prims):
    directions = sphere_grid()
    directions_t = torch.from_numpy(directions.reshape(1, -1, 3)).float()
    with torch.no_grad():
        log_r = prims.log_radius(directions_t).numpy().reshape(directions.shape[:-1])
    radius = np.exp(log_r)
    scale = prims.scale.detach().numpy()[0]
    rotation = prims.rotation.detach().numpy()[0]
    center = prims.center.detach().numpy()[0]
    log_r_max = np.abs(log_r).max()
    colormap = plt.get_cmap("RdBu_r")

    def log_r_colors(values):
        return colormap(0.5 + 0.5 * values / log_r_max)[..., :3]

    stages = [
        ("1  all SH coefficients = 0", "unit sphere in the normalized local frame",
         directions, np.broadcast_to(np.array([0.75, 0.76, 0.80]), directions.shape), 1.25, None),
        ("2  add SH degrees 2..4", r"$r(d) = \exp(\sum c_{lm} Y_{lm}(d))$,  surface at $\rho = r(d)$",
         directions * radius[..., None], log_r_colors(log_r), 1.25, None),
        ("3  scale by s", f"s = ({scale[0]:.2f}, {scale[1]:.2f}, {scale[2]:.2f}): axis-aligned",
         directions * radius[..., None] * scale, log_r_colors(log_r), 1.25, "local"),
        ("4  rotate by R, move to t", f"world: x = t + R (s * r(d) d),  t = ({center[0]:.2f}, "
         f"{center[1]:.2f}, {center[2]:.2f})",
         (directions * radius[..., None] * scale) @ rotation.T + center, log_r_colors(log_r), 1.45, "world"),
    ]
    # panels placed by hand, slightly overlapping (their 3D boxes are invisible), so the steps sit close
    panel_width, panel_step, panel_left = 0.25, 0.215, 0.0
    axes = []
    for k, (title, subtitle, surface, base, limit, frame) in enumerate(stages):
        ax = fig.add_axes([panel_left + k * panel_step, 0.10, panel_width, 0.80], projection="3d")
        colors = shaded(base, surface)
        if frame == "world":   # see-through, so the frame arrows inside the solid stay visible
            colors[..., 3] = 0.55
        ax.plot_surface(*np.moveaxis(surface, -1, 0), facecolors=colors, rstride=1, cstride=1,
                        linewidth=0, antialiased=False, shade=False)
        setup_3d(ax, limit, center / 2 if frame == "world" else (0.0, 0.0, 0.0), zoom=1.3)
        if frame == "local":
            for axis, name in zip(range(3), "xyz"):
                vector = np.zeros(3)
                vector[axis] = scale[axis]
                draw_arrow3d(ax, np.zeros(3), vector * 1.45, "#333333", f"$s_{name}$", lw=1.2)
        if frame == "world":
            for axis, name in zip(range(3), "xyz"):   # world axes at the origin
                vector = np.zeros(3)
                vector[axis] = 0.5
                draw_arrow3d(ax, np.zeros(3), vector, "#888888", name, lw=1.0)
            ax.text(0, 0, -0.28, "world origin", color="#777777", fontsize=8.5, ha="center", va="top")
            draw_arrow3d(ax, np.zeros(3), center, PARAM_COLORS["center"], None, lw=2.2)
            ax.text(*(center * 0.45 + np.array([0, 0, -0.22])), "t", color=PARAM_COLORS["center"],
                    fontsize=12, fontweight="bold", ha="center")
            for axis in range(3):                     # primitive axes: columns of R, length s_i
                draw_arrow3d(ax, center, rotation[:, axis] * scale[axis] * 1.6, "#333333", None, lw=1.2)
        ax.text2D(0.5, 0.99, title, transform=ax.transAxes, ha="center", va="top", fontsize=13,
                  fontweight="bold")
        ax.text2D(0.5, 0.03, subtitle, transform=ax.transAxes, ha="center", va="bottom", fontsize=10)
        axes.append(ax)
    # colour bar for log r
    cax = fig.add_axes([0.905, 0.22, 0.010, 0.56])
    norm = matplotlib.colors.Normalize(-log_r_max, log_r_max)
    bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=colormap), cax=cax)
    bar.set_label("log r(d)  (+ bulge, − dent vs. the ellipsoid)", fontsize=9)
    bar.ax.tick_params(labelsize=7)
    return axes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--L", type=int, default=4)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--out", default=os.path.join(ROOT, "outputs/sh_fitting/figures"))
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    prims = example_primitive(args.L, args.seed)
    n_params_code = prims.n_params_per_prim(args.L)
    saved = []

    # 1) SH basis pyramid
    fig = plt.figure(figsize=(10, 6.8), facecolor="white")
    grid = GridSpec(1, 1, figure=fig, left=0.01, right=0.99, top=0.85, bottom=0.01)
    fig.text(0.02, 0.965, f"Real spherical harmonics $Y_{{lm}}$, degrees 0..{args.L}", fontsize=14,
             fontweight="bold", va="top")
    fig.text(0.02, 0.905, r"used as $r(d) = \exp(\sum_{l=2}^{L}\sum_{m=-l}^{l} c_{lm} Y_{lm}(d))$;   "
                          "radius = |Y|, red: Y > 0, blue: Y < 0, grey: not part of the model",
             fontsize=10.5, color="#444444", va="top")
    draw_sh_pyramid(fig, grid[0], args.L)
    saved.append(os.path.join(args.out, f"primitive_sh_basis_L{args.L}.png"))
    fig.savefig(saved[-1], dpi=200, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

    # 2) parameter count
    fig = plt.figure(figsize=(10, 4.8), facecolor="white")
    draw_parameter_count(fig.add_axes([0.03, 0.02, 0.94, 0.95]), args.L, n_params_code)
    saved.append(os.path.join(args.out, f"primitive_params_L{args.L}.png"))
    fig.savefig(saved[-1], dpi=200, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

    # 3) construction of one example primitive: a wide strip for a 16:9 slide
    fig = plt.figure(figsize=(16, 4.8), facecolor="white")
    draw_construction(fig, prims)
    saved.append(os.path.join(args.out, f"primitive_construction_L{args.L}.png"))
    fig.savefig(saved[-1], dpi=200, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

    for path in saved:
        print(path)
    print("n_params_per_prim:", n_params_code)


if __name__ == "__main__":
    main()
