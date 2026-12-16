"""Baseline: K randomly initialized ellipsoids fitted jointly to the whole shape, compared with our runs.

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
import trimesh

from sh_prim.eval import eval_union
from sh_prim.fit import FitConfig, fit_parts
from sh_prim.init import random_init
from sh_prim.segment_adapter import GeometricTree, load_shape
from sh_prim.sh_primitive import SHPrimitives    # Type hint
from sh_prim.targets import ShapeTarget          # Type hint

OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"
FLOATS_PER_ELLIPSOID = 9    # centre 3, rotation 3, scale 3
# Table columns: label, key of the score, number format, which value is better (None: not compared)
COLUMNS = [("IoU@128", "iou@128", ".4f", max), ("BiSurfIoU", "bi_directional_surface_iou", ".4f", max),
           ("CD@2048", "CD_AVG@2048", ".4f", min), ("overlap", "overlap_amount", ".3f", None),
           ("#prims", "n_prims", ".4g", None), ("#floats", "n_floats", ".4g", None),
           ("time [s]", "seconds", ".0f", None)]
Scores = dict[str, float]   # one run's numbers, keyed like COLUMNS


def our_runs(pattern: str, shapes: list[str] | None) -> dict[str, list[dict]]:
    """Load the summary.json of each of our finished runs whose folder matches `pattern`, grouped by shape.

    Prints the folder of every run it uses.

    Args:
        pattern: Glob pattern of run folders under outputs/sh_fitting/, e.g. "*_L4_refine"
        shapes: Shape names to keep; None or empty keeps every shape that has a matching run

    Returns:
        A dict {shape name: [summary.json of run]}

    Raises:
        SystemExit: If no run matches, or a shape in `shapes` has no matching run
    """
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


def fit_random_ellipsoids(shape: ShapeTarget, K: int, iters: int, seed: int) -> SHPrimitives:
    """K random ellipsoids, optimized together through the hard-min union against the whole shape.

    Seeds the global torch and numpy RNGs with `seed`.

    Args:
        shape: Target shape from load_shape
        K: Number of ellipsoids
        iters: Number of Adam steps
        seed: Seed for the random init and the global RNGs

    Returns:
        SHPrimitives with K primitives of degree L=1 (ellipsoids), set to the best iterate of the fit
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    tree = GeometricTree(shape)
    whole_shape = tree.parts([tree.root] * K)   # every primitive's "part" is the whole shape
    ellipsoids = random_init(whole_shape, L=1, seed=seed)
    cfg = FitConfig(L=1, stage_degrees=(1,), stage_iters=(iters,), verbose=False)
    ellipsoids, _ = fit_parts(ellipsoids, whole_shape, cfg, mode="union")
    return ellipsoids


def save_run(out: Path, summary: dict, ellipsoids: SHPrimitives, pred_mesh: trimesh.Trimesh) -> None:
    """Write run to `out` path, with the same files as run.py.

    Creates `out` if needed.

    Args:
        out: Directory of the run
        summary: Run summary, written as summary.json
        ellipsoids: Fitted primitives, written as primitive_XX.obj meshes and primitives.npz
        pred_mesh: Mesh of the union of the primitives, written as full_mesh.obj
    """
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("primitive_*.obj"):     # an earlier run may have had a larger K
        old.unlink()
    pred_mesh.export(out / "full_mesh.obj")
    for i, mesh in enumerate(ellipsoids.explicit_meshes()):
        mesh.export(out / f"primitive_{i:02d}.obj")
    np.savez(out / "primitives.npz", **ellipsoids.state())
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


def scores(summary: dict) -> Scores:
    """Adds the output of a run to the summary dict provided

    Args:
        summary: Run summary with "evaluation" (metric name -> value) and "timing" ("total_fit_s") entries

    Returns:
        The evaluation metrics plus "seconds", the fit time in seconds
    """
    return {**summary["evaluation"], "seconds": summary["timing"]["total_fit_s"]}


def average_scores(runs: list[Scores]) -> Scores:
    """Average of each column over several runs.

    Args:
        runs: Scores of the runs; each must have every key in COLUMNS

    Returns:
        A dict {column key: mean over the runs}, only for the keys in COLUMNS
    """
    return {key: float(np.mean([run[key] for run in runs])) for _, key, _, _ in COLUMNS}


def table_rows(shape: str, ours: list[Scores], baseline: list[Scores]) -> list[str]:
    """The two rows of one shape, ours then the baseline. Formatted in markdown.

    Each cell is the average over the runs. Compared columns also show "± std" when there are several
    runs, and the better of the two means is in bold.

    Args:
        shape: Name shown in the first column
        ours: Scores of our runs, one per run
        baseline: Scores of the baseline runs, one per seed

    Returns:
        Two table rows. Formatted in markdown.
    """
    means = [average_scores(ours), average_scores(baseline)]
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


def comparison_table(results: dict[str, tuple[list[Scores], list[Scores]]]) -> str:
    """Table comparing ours with the baseline on every shape. Formatted in markdown.

    Two rows per shape, then two "mean" rows (the mean over shapes of the per-shape means) and a line
    counting on how many shapes ours is better in each compared column.

    Args:
        results: A dict {shape name: (our scores per run, baseline scores per seed)}

    Returns:
        The comparison table. Formatted in markdown.
    """
    lines = ["| shape | method | " + " | ".join(label for label, _, _, _ in COLUMNS) + " |",
             "|" + "---|" * (2 + len(COLUMNS))]
    for shape, (ours, baseline) in results.items():
        lines += table_rows(shape, ours, baseline)
    per_shape = [(average_scores(ours), average_scores(baseline)) for ours, baseline in results.values()]
    lines += table_rows("mean", [average_scores([o for o, _ in per_shape])], [average_scores([b for _, b in per_shape])])
    wins = [f"{label} {sum(better(o[key], b[key]) == o[key] for o, b in per_shape)}/{len(per_shape)}"
            for label, key, _, better in COLUMNS if better]
    return "\n".join(lines + ["", "Ours is better on: " + ", ".join(wins)]) + "\n"


def main() -> None:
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
        mean = average_scores(ours)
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
