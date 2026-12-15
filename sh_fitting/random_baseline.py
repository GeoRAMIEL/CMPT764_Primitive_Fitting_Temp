"""Baseline: K randomly initialised ellipsoids fitted jointly to the whole shape, compared with our runs.

This is our pipeline with its main ideas removed: no segmentation (every ellipsoid sees the whole
shape), no PCA init (random interior centre, random rotation, small sphere), no SH coefficients
(L = 1 leaves only the affine frame, i.e. an ellipsoid) and no adaptive split (K is fixed).
The loss, optimizer, point sampling and evaluation are the ones our method uses.

K is copied from finished runs of our method on the same shape. --ours selects them by folder name
under outputs/sh_fitting/ (quote the *):

  python random_baseline.py                                             # every <shape>_L4_refine run
  python random_baseline.py --ours "best_L4_refine_2026-12-15/*"        # runs collected in one folder
  python random_baseline.py --ours "*_L4_refine*" --shapes dog pot      # several runs per shape
  python random_baseline.py --budget floats

If several runs of a shape match, our row is their mean and K their mean count. The baseline is always
a mean over the seeds, so this compares a mean with a mean rather than our best run with a mean.

--budget prims:  K = our number of primitives (the baseline comparison).
--budget floats: K = our number of floats / 9 (harder control: an ellipsoid has 9 floats, an L=4
                 SH primitive 30).

Outputs (outputs/random_baseline/<ours>_<budget>/): comparison.md (mean ± std per shape, better value
in bold, plus the mean over the shapes) and, per baseline run, <shape>_s<seed>/ with the files run.py writes.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from sh_prim.eval import eval_union
from sh_prim.fit import FitConfig, fit_parts
from sh_prim.init import random_init
from sh_prim.segment_adapter import GeometricTree, load_shape

OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"
FLOATS_PER_ELLIPSOID = 9    # centre 3, rotation 3, scale 3
# Table columns: label, key of the score, number format, which value is better (None: not compared)
COLUMNS = [("IoU@128", "iou@128", ".4f", max), ("BiSurfIoU", "bi_directional_surface_iou", ".4f", max),
           ("CD@2048", "CD_AVG@2048", ".4f", min), ("overlap", "overlap_amount", ".3f", None),
           ("#prims", "n_prims", ".4g", None), ("#floats", "n_floats", ".4g", None),
           ("time [s]", "seconds", ".0f", None)]


def our_runs(pattern, shapes):
    """{shape: [summary.json of each matching run]}, optionally only for `shapes`."""
    runs = {}
    for path in sorted((OUTPUTS / "sh_fitting").glob(f"{pattern}/summary.json")):
        run = json.loads(path.read_text())
        if not shapes or run["shape"] in shapes:
            runs.setdefault(run["shape"], []).append(run)
            print(f"[ours] {run['shape']}: {path.parent.relative_to(OUTPUTS)}")
    missing = set(shapes or []) - set(runs)
    if missing or not runs:
        raise SystemExit(f"No run matches {OUTPUTS / 'sh_fitting' / pattern} for: {sorted(missing) or 'any shape'}")
    return runs


def fit_random_ellipsoids(shape, K, iters, seed):
    """K random ellipsoids, optimized together through the hard-min union against the whole shape."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    tree = GeometricTree(shape)
    whole_shape = tree.parts([tree.root] * K)   # every primitive's "part" is the whole shape
    ellipsoids = random_init(whole_shape, L=1, seed=seed)
    cfg = FitConfig(L=1, stage_degrees=(1,), stage_iters=(iters,), verbose=False)
    ellipsoids, _ = fit_parts(ellipsoids, whole_shape, cfg, mode="union")
    return ellipsoids


def save_run(out, summary, ellipsoids, pred_mesh):
    """Same files as run.py, so tools/render_compare.py works on the folder."""
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("primitive_*.obj"):     # an earlier run may have had a larger K
        old.unlink()
    pred_mesh.export(out / "full_mesh.obj")
    for i, mesh in enumerate(ellipsoids.explicit_meshes()):
        mesh.export(out / f"primitive_{i:02d}.obj")
    np.savez(out / "primitives.npz", **ellipsoids.state())
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


def scores(summary):
    """The table's numbers of one run, ours or baseline."""
    return {**summary["evaluation"], "seconds": summary["timing"]["total_fit_s"]}


def mean_scores(runs):
    return {key: float(np.mean([run[key] for run in runs])) for _, key, _, _ in COLUMNS}


def table_rows(shape, ours, baseline):
    """The two Markdown rows of one shape. ours, baseline: lists of scores, one per run."""
    means = [mean_scores(ours), mean_scores(baseline)]
    rows = []
    for method, runs, mean in zip(("ours", "random ellipsoids"), (ours, baseline), means):
        cells = []
        for _, key, number, better in COLUMNS:
            text = format(mean[key], number)
            if better and len(runs) > 1:
                text += f" ± {np.std([run[key] for run in runs]):{number}}"
            if better and mean[key] == better(m[key] for m in means):
                text = f"**{text}**"
            cells.append(text)
        rows.append(f"| {shape} | {method} | " + " | ".join(cells) + " |")
    return rows


def comparison_table(results):
    """Markdown table. results: {shape: (our scores per run, baseline scores per seed)}."""
    lines = ["| shape | method | " + " | ".join(label for label, _, _, _ in COLUMNS) + " |",
             "|" + "---|" * (2 + len(COLUMNS))]
    for shape, (ours, baseline) in results.items():
        lines += table_rows(shape, ours, baseline)
    per_shape = [(mean_scores(ours), mean_scores(baseline)) for ours, baseline in results.values()]
    lines += table_rows("mean", [mean_scores([o for o, _ in per_shape])], [mean_scores([b for _, b in per_shape])])
    wins = [f"{label} {sum(better(o[key], b[key]) == o[key] for o, b in per_shape)}/{len(per_shape)}"
            for label, key, _, better in COLUMNS if better]
    return "\n".join(lines + ["", "Ours is better on: " + ", ".join(wins)]) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ours", default="*_L4_refine", help="folder pattern of our runs under outputs/sh_fitting/")
    p.add_argument("--shapes", nargs="+", help="default: every shape that has such a run")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--budget", choices=["prims", "floats"], default="prims")
    p.add_argument("--iters", type=int, default=1200,
                   help="Adam steps; 1200 = what one L=4 primitive gets in our method (4 stages of 250 + 200 refine)")
    a = p.parse_args()
    out = OUTPUTS / "random_baseline" / f"{a.ours.replace('*', '').strip('_/')}_{a.budget}"

    results = {}
    for name, runs in our_runs(a.ours, a.shapes).items():
        ours = [scores(run) for run in runs]
        mean = mean_scores(ours)
        K = round(mean["n_prims"] if a.budget == "prims" else mean["n_floats"] / FLOATS_PER_ELLIPSOID)
        t0 = time.time()
        shape = load_shape(runs[0]["obj"])
        target_seconds = time.time() - t0
        baseline = []
        for seed in a.seeds:
            t0 = time.time()
            ellipsoids = fit_random_ellipsoids(shape, K, a.iters, seed)
            seconds = target_seconds + time.time() - t0     # as run.py: targets + fit, without evaluation
            evaluation, pred_mesh = eval_union(ellipsoids, shape.mesh)
            summary = dict(shape=name, obj=runs[0]["obj"], args=dict(vars(a), seed=seed, K=K),
                           evaluation=evaluation, timing=dict(total_fit_s=seconds))
            save_run(out / f"{name}_s{seed}", summary, ellipsoids, pred_mesh)
            baseline.append(scores(summary))
            print(f"[baseline] {name} seed {seed}: {K} ellipsoids, IoU {evaluation['iou@128']:.4f} "
                  f"(ours {mean['iou@128']:.4f})", flush=True)
        results[name] = (ours, baseline)

    used = ", ".join(f"{name} x{len(ours)}" for name, (ours, _) in results.items())
    table = f"Ours: `{a.ours}` (runs: {used}). Baseline: seeds {a.seeds}.\n\n" + comparison_table(results)
    (out / "comparison.md").write_text(table)
    print(f"\n{table}\n-> {out / 'comparison.md'}")


if __name__ == "__main__":
    main()
