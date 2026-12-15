"""Manim CE scenes for the CMPT 764 slide deck. Render all four with ./render.sh.

Every mobject uses only the four palette colors below (opacity is allowed).
PaletteScene checks this after every play() call and fails the render otherwise.
"""
from manim import *
import numpy as np

BG, INK, BLUE, RED = "#FFFFFF", "#181C24", "#2166AC", "#B2182B"
PALETTE = {BG, INK, BLUE, RED}
FONT = "Inter"
config.background_color = BG


# ---------------------------------------------------------------- helpers
def T(s, size=28, color=INK, weight=NORMAL, **kw):
    return Text(s, font=FONT, font_size=size, color=color, weight=weight, **kw)


def P3(pts2):
    return [np.array([x, y, 0.0]) for x, y in pts2]


def poly(pts2, **kw):
    return Polygon(*P3(pts2), **kw)


def path(pts2, **kw):
    return VMobject(**kw).set_points_as_corners(P3(pts2))


def pip(pts, pg):
    """Even-odd point-in-polygon test. pts (M,2), pg (N,2)."""
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), bool)
    j = len(pg) - 1
    for i in range(len(pg)):
        xi, yi, xj, yj = pg[i, 0], pg[i, 1], pg[j, 0], pg[j, 1]
        hit = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi)
        inside ^= hit
        j = i
    return inside


def hatch(inside, bbox, spacing=0.3, angle=PI / 4, step=0.02, **style):
    """Diagonal hatch lines clipped to the region where inside(points) is True."""
    x0, y0, x1, y1 = bbox
    d = np.array([np.cos(angle), np.sin(angle)])
    n = np.array([-d[1], d[0]])
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    R = np.hypot(x1 - x0, y1 - y0) / 2
    ts = np.arange(-R, R, step)
    g = VGroup()
    for o in np.arange(-R, R, spacing):
        pts = c + o * n + ts[:, None] * d
        m = inside(pts)
        edges = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a > 4:
                g.add(Line(P3([pts[a]])[0], P3([pts[b - 1]])[0], **style))
    return g


def resample(pts, n):
    """Resample an open polyline to n points, uniform in arc length."""
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    u = np.linspace(0, s[-1], n)
    return np.c_[np.interp(u, s, pts[:, 0]), np.interp(u, s, pts[:, 1])]


def longest_run(mask):
    """Indices of the longest circular run of True in mask."""
    n = len(mask)
    if mask.all():
        return np.arange(n)
    start = int(np.flatnonzero(~mask)[0])
    m = np.roll(mask, -start)
    edges = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
    a, b = max(zip(edges[::2], edges[1::2]), key=lambda ab: ab[1] - ab[0])
    return (np.arange(a, b) + start) % n


def pulses(n):
    """Rate function: n smooth there-and-back pulses that end at the start state."""
    return lambda t: float(np.sin(n * PI * t) ** 2)


def backed(label, buff=0.12):
    """Label on a canvas-colored plate, so it stays legible on top of hatching."""
    plate = SurroundingRectangle(label, buff=buff, corner_radius=0.08, stroke_width=0,
                                 color=BG, fill_color=BG, fill_opacity=0.94)
    return VGroup(plate, label)


def xfade(old, new):
    """Cross-fade two labels that share a position: old leaves before new arrives."""
    return [FadeOut(old, rate_func=squish_rate_func(smooth, 0, 0.45)),
            FadeIn(new, rate_func=squish_rate_func(smooth, 0.55, 1))]


class PaletteScene(Scene):
    def play(self, *args, **kwargs):
        super().play(*args, **kwargs)
        self.check_palette()

    def check_palette(self):
        def ok(c):
            return c.to_hex().upper() in PALETTE

        for top in self.mobjects:
            for m in top.get_family():
                if not isinstance(m, VMobject) or len(m.points) == 0:
                    continue
                if m.get_fill_opacity() > 0:
                    assert ok(m.get_fill_color()), f"fill {m.get_fill_color()} on {m}"
                if m.get_stroke_width() > 0 and m.get_stroke_opacity() > 0:
                    assert ok(m.get_stroke_color()), f"stroke {m.get_stroke_color()} on {m}"

    def fade_all(self, run_time=0.6):
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=run_time)
        self.wait(0.2)


# ---------------------------------------------------------------- Slide 6
class CutFaceDontCare(PaletteScene):
    def construct(self):
        cy, SX, SY, GAP = -0.4, 4.8, 2.6, 0.5

        def blob_r(th):
            return 1 + 0.07 * np.cos(2 * th + 0.6) + 0.05 * np.cos(3 * th - 1.0) + 0.025 * np.cos(5 * th + 0.3)

        def blob(n):
            th = np.linspace(0, TAU, n, endpoint=False)
            r = blob_r(th)
            return np.c_[SX * r * np.cos(th), SY * r * np.sin(th) + cy]

        def in_blob(pts):
            u, v = pts[:, 0] / SX, (pts[:, 1] - cy) / SY
            return np.hypot(u, v) < blob_r(np.arctan2(v, u))

        def cut(y):
            return 0.55 + 0.36 * np.sin(1.25 * y + 0.6)

        def overhang(y):
            return 0.12 + 0.85 * np.cos(np.clip((y - cy) / 2.5, -1, 1) * PI / 2) ** 2

        def side(shift, left=True, n_arc=320, n_cut=120):
            """Blob clipped by the (shifted) cut curve: outer arc + cut curve, CCW."""
            B = blob(4000)
            m = B[:, 0] < cut(B[:, 1]) + shift(B[:, 1])
            idx = longest_run(m if left else ~m)
            arc = resample(B[idx], n_arc)
            ys = np.linspace(arc[-1, 1], arc[0, 1], n_cut + 2)[1:-1]
            return np.vstack([arc, np.c_[cut(ys) + shift(ys), ys]]), n_arc

        zero = lambda y: 0 * y
        k_pts, n_arc = side(zero)
        nb_pts, _ = side(zero, left=False)
        v1_pts, _ = side(lambda y: 0 * y - GAP)
        fix_pts, _ = side(overhang)

        zone_k = poly(k_pts, stroke_width=0, fill_color=BLUE, fill_opacity=0.16)
        zone_n = poly(nb_pts, stroke_width=0, fill_color=RED, fill_opacity=0.07)
        hatch_n = hatch(lambda p: in_blob(p) & (p[:, 0] > cut(p[:, 1])), (-5.4, -3.6, 5.8, 2.8),
                        color=RED, stroke_width=2.5, stroke_opacity=0.6)
        cut_face = path(k_pts[n_arc - 1:], color=RED, stroke_width=8)
        outline = poly(blob(600), color=INK, stroke_width=4)
        prim_style = dict(color=BLUE, stroke_width=5, fill_color=BLUE, fill_opacity=0.45)
        prim = poly(v1_pts, **prim_style)
        prim_fix = poly(fix_pts, **prim_style)
        # The band between the shifted and the true cut, clipped to the outline. (A Difference of
        # k_pts and v1_pts shares the outer arc, and Manim's boolean op then shades a wedge of part k.)
        ys = np.linspace(cy - 3.2, cy + 3.2, 160)
        band = np.vstack([np.c_[cut(ys) - GAP, ys], np.c_[cut(ys[::-1]), ys[::-1]]])
        gap = Intersection(poly(band), poly(blob(600)), color=RED, stroke_width=3,
                           fill_color=RED, fill_opacity=0.15)
        for z, m in enumerate([zone_k, zone_n, hatch_n, prim, gap, cut_face, outline]):
            m.set_z_index(z)

        # The three labels of sh_fitting's PartSet.labels() (sh_prim/targets.py) for part k
        lab_k = VGroup(T("Part k", 34, INK, BOLD), T("label 1", 26)).arrange(DOWN, buff=0.14)
        lab_k.move_to([-2.35, cy, 0])
        lab_n = backed(VGroup(T("Other part", 28, RED, BOLD), T("label −1", 24, RED)).arrange(DOWN, buff=0.1))
        lab_n.move_to([3.25, cy - 0.1, 0])
        lab_o = T("Outside the shape: label 0", 26).move_to([-4.2, 3.0, 0])
        VGroup(lab_k, lab_n, lab_o).set_z_index(10)

        def header(s, color):
            return T(s, 36, color, SEMIBOLD).move_to([4.6, 3.35, 0])

        def callout(s, color, tip):
            lab = T(s, 34, color, BOLD).move_to([4.7, -3.45, 0])
            arrow = Arrow(lab.get_left() + 0.15 * LEFT, tip, color=color, stroke_width=5, buff=0.08,
                          max_tip_length_to_length_ratio=0.12)
            return VGroup(lab, arrow).set_z_index(10)

        head = header("Labels of part k", INK)
        head_v1 = header("If −1 were 0", RED)
        head_fix = header("−1 is ignored", BLUE)
        ylo = k_pts[n_arc + 14, 1]
        call_v1 = callout("gap at the cut", RED, [cut(ylo) - GAP / 2, ylo, 0])
        call_fix = callout("free overhang", BLUE, [cut(ylo + 0.25) + 0.05, ylo + 0.25, 0])

        # Phase 1: the three labels (1 in part k, 0 outside the shape, -1 in another part)
        self.wait(0.2)
        self.play(Create(outline), FadeIn(zone_k), FadeIn(zone_n), FadeIn(head), run_time=0.9)
        self.play(Create(cut_face), LaggedStart(*[Create(l) for l in hatch_n], lag_ratio=0.03),
                  LaggedStart(FadeIn(lab_k), FadeIn(lab_n), FadeIn(lab_o), lag_ratio=0.3), run_time=1.1)
        self.wait(1.1)

        # Phase 2: counterfactual: with the other part labelled 0, the primitive stops short of the cut
        self.play(*xfade(head, head_v1), DrawBorderThenFill(prim), run_time=1.0)
        self.play(FadeIn(gap), FadeIn(call_v1), run_time=0.4)
        self.play(gap.animate(rate_func=pulses(3)).set_fill(opacity=0.9), run_time=1.6)
        self.wait(0.3)

        # Phase 3: -1 points are left out of the occupancy losses, so the primitive may overhang
        self.play(*xfade(head_v1, head_fix), FadeOut(call_v1), run_time=0.5)
        self.play(Transform(prim, prim_fix), FadeOut(gap), run_time=1.5, rate_func=smooth)
        self.play(FadeIn(call_fix), run_time=0.4)
        self.play(prim.animate(rate_func=pulses(1)).set_fill(opacity=0.7), run_time=1.0)
        self.wait(1.0)
        self.fade_all()


# ---------------------------------------------------------------- Slide 8
def star_stages(tgt, degrees):
    """PCA ellipse of a polygon, then least-squares star-domain fits r(phi) of rising degree.

    2D analogue of the SH primitive: affine frame (center, axes, scales) times a
    radial function exp(sum of circular harmonics up to degree L).
    """
    lo, hi = tgt.min(0), tgt.max(0)
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], 0.03), np.arange(lo[1], hi[1], 0.03))
    g = np.c_[gx.ravel(), gy.ravel()]
    g = g[pip(g, tgt)]
    mu = g.mean(0)
    lam, V = np.linalg.eigh(np.cov((g - mu).T))
    M = V @ np.diag(2 * np.sqrt(lam))  # uniform ellipse: semi-axis = 2 * sqrt(variance)
    q = (tgt - mu) @ np.linalg.inv(M).T
    rho, ang = np.hypot(q[:, 0], q[:, 1]), np.arctan2(q[:, 1], q[:, 0])
    phi = np.linspace(0, TAU, 360, endpoint=False)

    def basis(a, L):
        cols = [np.ones_like(a)]
        for k in range(1, L + 1):
            cols += [np.cos(k * a), np.sin(k * a)]
        return np.stack(cols, 1)

    def canon(c):  # counter-clockwise, starting on the +x side of the center
        c = c[::-1] if np.linalg.det(M) < 0 else c
        return c

    ring = canon(np.c_[np.cos(phi), np.sin(phi)] @ M.T)
    start = int(np.argmax(ring[:, 0] / np.hypot(ring[:, 0], ring[:, 1])))
    out = []
    for L in degrees:
        if L == 0:
            r = np.ones_like(phi)
        else:
            coef = np.linalg.lstsq(basis(ang, L), np.log(rho), rcond=None)[0]
            r = np.exp(basis(phi, L) @ coef)
        curve = mu + (r[:, None] * np.c_[np.cos(phi), np.sin(phi)]) @ M.T
        out.append(np.roll(canon(curve), -start, axis=0))
    return mu, out


class DegreeSchedule(PaletteScene):
    def construct(self):
        # ---- left: masked slice with the target part and its don't-care neighbor
        fc, fs = np.array([-3.55, 0.0]), 6.5
        frame = Square(fs, color=INK, stroke_width=3).move_to([*fc, 0])
        th = np.linspace(0, TAU, 720, endpoint=False)

        def bump(a, a0, w):
            return np.exp(-(np.angle(np.exp(1j * (a - a0))) / w) ** 2)

        logr = (0.30 * np.cos(th - 2.8) + 0.20 * np.cos(3 * th - 0.4) + 0.10 * np.cos(4 * th + 0.2)
                + 0.45 * bump(th, 0.2, 0.45))
        ca, sa = np.cos(48 * DEGREES), np.sin(48 * DEGREES)
        A = 1.15 * np.array([[ca, -sa], [sa, ca]]) @ np.diag([1.6, 1.2])
        tgt = fc + np.array([0.1, -0.2]) + (np.exp(logr)[:, None] * np.c_[np.cos(th), np.sin(th)]) @ A.T
        mu, stages = star_stages(tgt, [0, 2, 3, 4])

        nc = fc + np.array([-3.0, -3.3])
        nb = nc + (3.3 * (1 + 0.04 * np.cos(3 * th + 1.0)))[:, None] * np.c_[np.cos(th), np.sin(th)]
        half = fs / 2 - 0.02

        def in_frame(p):
            return (np.abs(p[:, 0] - fc[0]) < half) & (np.abs(p[:, 1] - fc[1]) < half)

        def in_dc(p):
            return in_frame(p) & pip(p, nb) & ~pip(p, tgt)

        dc_fill = Difference(Intersection(poly(nb), Square(fs).move_to([*fc, 0])), poly(tgt),
                             stroke_width=0, fill_color=RED, fill_opacity=0.07)
        dc_hatch = hatch(in_dc, (fc[0] - half, fc[1] - half, fc[0] + half, fc[1] + half),
                         color=RED, stroke_width=2.5, stroke_opacity=0.6)
        nb_edge = path(nb[longest_run(in_frame(nb) & ~pip(nb, tgt))], color=INK, stroke_width=3)
        tgt_fill = poly(tgt, stroke_width=0, fill_color=BLUE, fill_opacity=0.16)
        tgt_dash = DashedVMobject(poly(tgt, color=INK, stroke_width=4), num_dashes=64, dashed_ratio=0.55)
        lab_k = T("Part k", 28, BLUE, BOLD).move_to([*mu, 0])
        lab_dc = backed(T("don't-care", 26, RED, BOLD)).move_to([fc[0] - 1.9, fc[1] - 2.7, 0])
        contour = poly(stages[0], color=BLUE, stroke_width=7, fill_color=BLUE, fill_opacity=0.14)
        tip = tgt[np.argmax(tgt @ np.array([ca, sa]))]
        ring = Circle(0.62, color=RED, stroke_width=7).move_to([*tip, 0])
        lab_tip = T("band_keep_positive", 26, RED, BOLD)
        lab_tip.move_to([fc[0] - half + 0.25 + lab_tip.width / 2, fc[1] + half - 0.45, 0])
        for z, m in enumerate([dc_fill, dc_hatch, tgt_fill, nb_edge, contour, tgt_dash, frame, ring]):
            m.set_z_index(z)
        VGroup(lab_k, lab_dc, lab_tip).set_z_index(10)

        # ---- right: four-stage timeline
        names = ["Affine", "ℓ ≤ 2", "ℓ ≤ 3", "ℓ ≤ 4"]
        x0, x1, mx = 1.95, 6.55, 1.3
        rows, acts = VGroup(), []
        ys = [2.1, 0.7, -0.7, -2.1]
        rail = Line([mx, ys[0], 0], [mx, ys[-1], 0], color=INK, stroke_width=3, stroke_opacity=0.25)
        for name, y in zip(names, ys):
            ring_m = Circle(0.2, color=INK, stroke_width=3, fill_color=BG, fill_opacity=1).move_to([mx, y, 0])
            dot = Circle(0.2, color=BLUE, stroke_width=3, fill_color=BLUE, fill_opacity=1).move_to([mx, y, 0])
            lab = T(name, 36, INK, SEMIBOLD)
            lab.move_to([x0 + lab.width / 2, y + 0.16, 0]).set_opacity(0.4)
            steps = T("250 steps", 24, INK)
            steps.move_to([x1 - steps.width / 2, y + 0.16, 0]).set_opacity(0.55)
            track = Rectangle(width=x1 - x0, height=0.14, stroke_width=0, fill_color=INK, fill_opacity=0.12)
            track.move_to([(x0 + x1) / 2, y - 0.38, 0])
            bar = track.copy().set_fill(BLUE, 1)
            rows.add(VGroup(ring_m, lab, steps, track))
            acts.append((dot, lab, bar))
        rail.set_z_index(-1)

        def stage(i):
            dot, lab, bar = acts[i]
            return [FadeIn(dot, run_time=0.3), lab.animate(run_time=0.3).set_opacity(1),
                    GrowFromEdge(bar, LEFT, rate_func=linear)]

        self.wait(0.2)
        self.play(Create(frame), FadeIn(dc_fill), FadeIn(tgt_fill), Create(nb_edge),
                  LaggedStart(*[Create(l) for l in dc_hatch], lag_ratio=0.03),
                  FadeIn(rail), FadeIn(rows, lag_ratio=0.15), run_time=1.0)
        self.play(Create(tgt_dash), FadeIn(lab_k), FadeIn(lab_dc), run_time=0.6)

        self.play(GrowFromPoint(contour, [*mu, 0]), *stage(0), run_time=1.3)
        self.wait(0.3)
        for i in (1, 2):
            self.play(Transform(contour, poly(stages[i]).match_style(contour)), *stage(i), run_time=1.4)
            self.wait(0.3)
        self.play(Transform(contour, poly(stages[3]).match_style(contour)), *stage(3),
                  FadeIn(ring, scale=1.6, run_time=0.5), FadeIn(lab_tip, run_time=0.5), run_time=1.4)
        self.play(ring.animate(rate_func=pulses(2)).scale(1.3).set_stroke(opacity=0.35), run_time=1.3)
        self.wait(1.4)
        self.fade_all()


# ---------------------------------------------------------------- Slide 9
class AdaptiveTreeSplit(PaletteScene):
    def construct(self):
        # ---- right: dog silhouette (faces right), cut into parts the way the part tree cuts it
        def ell(w, h, x, y, rot=0.0):
            return Ellipse(width=w, height=h).rotate(rot * DEGREES).move_to([x, y, 0])

        def half(x, y, ang=0.0):
            """Half-plane on the +direction side of a line through (x, y)."""
            r = Rectangle(width=20, height=20).move_to([10, 0, 0])
            return r.rotate(ang * DEGREES, about_point=ORIGIN).shift([x, y, 0])

        def fit(region, L, grow=1.0, **style):
            """Degree-L star-domain fit of a region: the 2D stand-in for one SH primitive."""
            pts = np.array([region.point_from_proportion(t)[:2] for t in np.linspace(0, 1, 500, endpoint=False)])
            mu, (curve,) = star_stages(pts, [L])
            style = style or dict(color=BLUE, stroke_width=3, fill_color=BLUE, fill_opacity=0.42)
            return poly(mu + grow * (curve - mu), **style)

        body, tail = ell(3.7, 1.75, 3.2, 0.5), ell(1.75, 0.3, 1.02, 1.5, -38)
        dog_shape = Union(
            body, tail,
            ell(1.8, 1.05, 4.8, 1.15, 40),                 # neck
            ell(1.35, 1.15, 5.5, 1.7),                     # head
            ell(1.1, 0.5, 6.22, 1.5),                      # snout
            ell(0.7, 0.5, 5.2, 2.15, 25),                  # ear
            RoundedRectangle(width=0.66, height=1.5, corner_radius=0.28).move_to([2.3, -0.8, 0]),
            RoundedRectangle(width=0.66, height=1.5, corner_radius=0.28).move_to([4.12, -0.8, 0]),
        )
        dog = dog_shape.copy().set_style(stroke_color=INK, stroke_width=4, fill_color=INK,
                                         fill_opacity=0.07).set_z_index(5)
        NECK, MID, LAP = (4.55, 0.95, 40), 3.22, 0.25      # cut lines; LAP = overlap after refinement
        nx, ny = np.cos(NECK[2] * DEGREES), np.sin(NECK[2] * DEGREES)
        tail_r = Difference(tail, body)
        torso_r = Difference(Difference(dog_shape, half(*NECK)), tail)
        head_r = Intersection(dog_shape, half(*NECK))
        head_lap = Intersection(dog_shape, half(NECK[0] - LAP * nx, NECK[1] - LAP * ny, NECK[2]))

        p_root = fit(dog_shape, 0)
        p_head, p_body, p_tail = fit(head_r, 3), fit(torso_r, 3), fit(tail_r, 2)
        p_rear = fit(Difference(torso_r, half(MID, 0)), 3, 1.03)
        p_front = fit(Intersection(torso_r, half(MID, 0)), 3, 1.03)
        # After joint refinement: parts may overlap by LAP. One more 2D degree (11 radial
        # coefficients) stands in for the extra freedom of a 3D degree-4 primitive (25).
        refined = {
            "head": fit(head_lap, 5, 1.05), "tail": fit(tail_r, 2, 1.08),
            "rear": fit(Difference(torso_r, half(MID + LAP, 0)), 5, 1.05),
            "front": fit(Intersection(torso_r, half(MID - LAP, 0)), 5, 1.05),
        }
        tail_hot = tail_r.copy().set_style(fill_color=RED, fill_opacity=0.85, stroke_width=0).set_z_index(6)
        plane = DashedLine([MID, 1.95, 0], [MID, -1.95, 0], color=INK, stroke_width=4,
                           dash_length=0.16).set_z_index(7)
        try_style = dict(color=INK, stroke_width=3.5)
        cands = VGroup(*[DashedVMobject(fit(r, 3, **try_style), num_dashes=26) for r in (
            Difference(head_r, half(5.85, 0)), Intersection(head_r, half(5.85, 0)))]).set_z_index(7)

        def uncovered(*prims):
            return Difference(dog_shape, Union(*prims), stroke_width=0, fill_color=RED,
                              fill_opacity=0.85).set_z_index(6)

        seams = uncovered(p_head, p_tail, p_rear, p_front)
        seams_after = uncovered(*refined.values())

        # ---- left: binary part tree
        pos = {"root": (-3.9, 2.75), "A": (-5.4, 1.25), "B": (-2.6, 1.25), "A1": (-6.05, -0.25),
               "A2": (-4.75, -0.25), "B1": (-3.3, -0.25), "B2": (-1.9, -0.25),
               "B1a": (-3.95, -1.75), "B1b": (-2.65, -1.75)}
        at = {k: np.array([x, y, 0.0]) for k, (x, y) in pos.items()}

        def node(k, kind="pf"):
            style = {"pf": dict(color=BLUE, fill_color=BLUE, fill_opacity=1),
                     "cut": dict(color=BLUE, fill_color=BG, fill_opacity=1),
                     "try": dict(color=INK, fill_color=BG, fill_opacity=1)}[kind]
            return Circle(0.3, stroke_width=5, **style).move_to(at[k]).set_z_index(3)

        def edge(a, b, dashed=False):
            cls, kw = (DashedLine, dict(dash_length=0.12)) if dashed else (Line, {})
            return cls(at[a], at[b], color=INK, stroke_width=4, **kw).set_z_index(1)

        N = {k: node(k) for k in ["root", "A", "B", "B1", "B2"]}
        N.update({k: node(k, "cut") for k in ["B1a", "B1b"]})
        N.update({k: node(k, "try") for k in ["A1", "A2"]})
        halo = Circle(0.3, color=RED, stroke_width=7).move_to(at["B"]).set_z_index(4)
        divider = Line([-0.55, 3.3, 0], [-0.55, -2.5, 0], color=INK, stroke_width=2, stroke_opacity=0.15)

        def cap(left, right, lc=INK, rc=INK):
            g = VGroup()
            if left:
                g.add(T(left, 30, lc, SEMIBOLD).move_to([-3.9, -3.3, 0]))
            if right:
                g.add(T(right, 30, rc, BOLD).move_to([3.5, -3.3, 0]))
            return g

        def grow(parent, kids, dashed=False):
            es = [edge(parent, k, dashed) for k in kids]
            return es, [Create(e) for e in es] + [GrowFromPoint(N[k], at[parent]) for k in kids]

        # 1. root: one primitive, poor fit
        self.wait(0.2)
        c = cap("1 prim", "IoU < 0.80", rc=RED)
        self.play(Create(dog), FadeIn(divider), GrowFromCenter(N["root"]), run_time=0.7)
        self.play(FadeIn(p_root, scale=0.7), FadeIn(c), run_time=0.5)
        self.wait(0.4)

        # 2. split along PartField children
        c2 = cap("PartField split", None)
        _, anims = grow("root", ["A", "B"])
        self.play(*anims, ReplacementTransform(p_root, p_body), TransformFromCopy(p_root, p_head),
                  *xfade(c, c2), run_time=1.0)
        self.wait(0.3)

        # 3. thin tail: volume passes, surface coverage fails
        c3 = cap("IoU ≥ 0.80", "cov < 0.95", rc=RED)
        self.play(*xfade(c2, c3), FadeIn(tail_hot), FadeIn(halo), run_time=0.4)
        self.play(tail_hot.animate(rate_func=pulses(2)).set_fill(opacity=0.25),
                  halo.animate(rate_func=pulses(2)).scale(1.5), run_time=0.9)
        c4 = cap("coverage split", "CD 1.52 → 0.087")
        _, anims = grow("B", ["B1", "B2"])
        self.play(*anims, FadeOut(halo), FadeOut(tail_hot), GrowFromPoint(p_tail, [1.7, 0.95, 0]),
                  *xfade(c3, c4), run_time=0.9)
        self.wait(0.5)

        # 4. geometric fallback: 2-means bisector plane
        c5 = cap("2-means plane", None)
        _, anims = grow("B1", ["B1a", "B1b"], dashed=True)
        self.play(Create(plane, run_time=0.4), *xfade(c4, c5), *anims,
                  ReplacementTransform(p_body, p_rear), TransformFromCopy(p_body, p_front), run_time=1.0)
        self.wait(0.5)

        # 5. rejected split collapses back
        c6 = cap("ΔIoU < 0.02", "split undone")
        es, anims = grow("A", ["A1", "A2"], dashed=True)
        self.play(*anims, FadeIn(cands), FadeOut(plane), *xfade(c5, c6[0]), run_time=0.6)
        self.wait(0.2)
        self.play(*[Uncreate(e) for e in es], FadeOut(cands, scale=0.7), FadeIn(c6[1]),
                  *[N[k].animate.move_to(at["A"]).set_opacity(0) for k in ["A1", "A2"]], run_time=0.6)
        self.remove(N["A1"], N["A2"])
        self.wait(0.2)

        # 6. joint refinement of the hard-min union closes the seams
        c7 = cap("joint refine", "up to +0.022 IoU")
        self.play(*xfade(c6, c7[0]), FadeIn(seams), run_time=0.6)
        self.play(Transform(p_head, refined["head"]), Transform(p_tail, refined["tail"]),
                  Transform(p_rear, refined["rear"]), Transform(p_front, refined["front"]),
                  FadeOut(seams), FadeIn(seams_after), FadeIn(c7[1]), run_time=1.0)
        self.wait(1.0)
        self.fade_all()


# ---------------------------------------------------------------- Slide 12
SHAPES = ["dog", "hand", "pot", "sofa", "rod"]
# IoU@128 from sh_fitting/RESULTS.md (2026-12-12, one seed); SH-L4_refine from
# outputs/sh_fitting/best_L4_refine_2026-12-15 (best of 4 runs per shape)
IOU = [
    ("no_split_K8", BLUE, 0.30, [0.8894, 0.8949, 0.8732, 0.7861, 0.9725]),
    ("SH-default", BLUE, 0.55, [0.9497, 0.8988, 0.9185, 0.9382, 0.8831]),
    ("SH-L4", BLUE, 0.85, [0.9526, 0.9140, 0.9475, 0.9431, 0.9033]),
    ("SH-L4_refine", RED, 1.00, [0.9658, 0.9217, 0.9642, 0.9513, 0.9066]),
]
DOG_CD = {"SH-default": 0.0871, "SH-iou_only": 1.5179}  # CD@2048


class AblationBars(PaletteScene):
    def construct(self):
        # ---- part 1: IoU@128 grouped bars (axis starts at 0.75)
        y0, unit, lo = -2.6, 19.0, 0.75
        xa, xb = -5.6, 6.5
        Y = lambda v: y0 + (v - lo) * unit
        grid, ticks = VGroup(), VGroup()
        for v in [0.75, 0.80, 0.85, 0.90, 0.95, 1.00]:
            base = v == lo
            grid.add(Line([xa, Y(v), 0], [xb, Y(v), 0], color=INK, stroke_width=3 if base else 2,
                          stroke_opacity=1 if base else 0.14))
            t = T(f"{v:.2f}"[1:] if v < 1 else "1.0", 24)
            ticks.add(t.move_to([xa - 0.2 - t.width / 2, Y(v), 0]))
        ylab = T("IoU@128", 26, INK, SEMIBOLD)
        ylab.move_to([-6.75 + ylab.width / 2, 3.35, 0])
        gx = [-4.35 + 2.4 * i for i in range(5)]
        xlabs = VGroup(*[T(s, 28, INK, SEMIBOLD).move_to([x, y0 - 0.45, 0]) for s, x in zip(SHAPES, gx)])
        bw, pitch = 0.44, 0.48

        legend, runs = VGroup(), []
        for r, (name, col, op, vals) in enumerate(IOU):
            sw = Square(0.3, stroke_width=0, fill_color=col, fill_opacity=op)
            item = VGroup(sw, T(name, 24, INK, SEMIBOLD)).arrange(RIGHT, buff=0.15)
            legend.add(item)
            bars = VGroup()
            for i, v in enumerate(vals):
                b = Rectangle(width=bw, height=(v - lo) * unit, stroke_width=0, fill_color=col, fill_opacity=op)
                bars.add(b.move_to([gx[i] + (r - 1.5) * pitch, Y(v) - b.height / 2, 0]))
            runs.append(bars)
        legend.arrange(RIGHT, buff=0.5).move_to([1.55, 3.35, 0])
        for item in legend:
            item.save_state()
            item.set_opacity(0.25)

        def value(v, bar, color):
            return T(f"{v:.3f}"[1:], 24, color, BOLD).next_to(bar, UP, buff=0.1)

        best = VGroup(*[value(v, b, RED) for v, b in zip(IOU[3][3], runs[3])])
        rod_k8 = value(IOU[0][3][4], runs[0][4], BLUE)

        self.wait(0.2)
        self.play(FadeIn(grid), FadeIn(ticks), FadeIn(ylab), FadeIn(xlabs), FadeIn(legend), run_time=0.7)
        for r, bars in enumerate(runs):
            self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.12),
                      Restore(legend[r]), run_time=0.65)
            self.wait(0.1)
        self.play(FadeIn(best, shift=0.15 * UP, lag_ratio=0.1), FadeIn(rod_k8, shift=0.15 * UP), run_time=0.5)
        self.play(runs[3].animate(rate_func=pulses(1)).set_fill(opacity=0.55), run_time=0.6)
        self.wait(0.8)
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.5)

        # ---- part 2: dog Chamfer distance, with vs. without the coverage criterion
        title = T("dog · CD@2048", 38, INK, SEMIBOLD).move_to([0, 2.7, 0])
        bx, full, bh = -3.4, 8.6, 1.0
        scale = full / DOG_CD["SH-iou_only"]
        rows = {}
        for (name, v), y, col in zip(DOG_CD.items(), [1.05, -0.55], [BLUE, RED]):
            lab = T(name, 30, INK, SEMIBOLD)
            lab.move_to([bx - 0.3 - lab.width / 2, y, 0])
            bar = Rectangle(width=v * scale, height=bh, stroke_width=0, fill_color=col, fill_opacity=1)
            bar.move_to([bx + bar.width / 2, y, 0])
            val = T(f"{v:.3f}", 32, col, BOLD).next_to(bar, RIGHT, buff=0.2)
            rows[name] = (lab, bar, val)
        ok, bad = rows["SH-default"], rows["SH-iou_only"]
        worse = T("17× worse", 58, RED, BOLD).move_to([1.0, -2.35, 0])
        axis = Line([bx, 1.85, 0], [bx, -1.35, 0], color=INK, stroke_width=3)

        self.play(FadeIn(title), FadeIn(axis), FadeIn(ok[0]), FadeIn(bad[0]), run_time=0.5)
        self.play(GrowFromEdge(ok[1], LEFT), FadeIn(ok[2]), run_time=0.5)
        self.play(GrowFromEdge(bad[1], LEFT), run_time=1.1, rate_func=rush_into)
        self.play(FadeIn(bad[2]), FadeIn(worse, scale=1.4), run_time=0.4)
        self.play(bad[1].animate(rate_func=pulses(3)).set_fill(opacity=0.45),
                  worse.animate(rate_func=pulses(3)).scale(1.08), run_time=1.5)
        self.wait(0.8)
        self.fade_all()
