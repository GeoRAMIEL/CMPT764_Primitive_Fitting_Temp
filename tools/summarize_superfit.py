"""Tabulate SuperFit's own evaluation metrics for every shape in a run directory.

Usage: python tools/summarize_superfit.py <run_dir>
<run_dir>/<shape>/final_content.pkl is the Stats dict written by scripts/mesh_to_assembly.py.
Metrics are in SuperFit's normalized frame ([-0.9, 0.9]^3), against its re-meshed target.
"""
import pickle
import re
import sys
from pathlib import Path

COLUMNS = {  # header -> key under "evaluation.evaluation."
    "IoU@128": "iou@128",
    "BiSurfIoU": "bi_directional_surface_iou",
    "CD@2048": "CD_AVG@2048",
    "EMD": "emd",
    "#prims": "n_prims",
    "overlap": "overlap_amount",
}


def main(run_dir):
    print(f"{'shape':6s} " + " ".join(f"{h:>10s}" for h in COLUMNS) + f" {'rounds':>7s} {'time[s]':>8s}")
    for pkl in sorted(Path(run_dir).glob("*/final_content.pkl")):
        stats = pickle.load(open(pkl, "rb"))
        vals = [float(stats[f"evaluation.evaluation.{k}"]) for k in COLUMNS.values()]
        row = " ".join(f"{v:10.4f}" if h != "#prims" else f"{int(v):10d}" for h, v in zip(COLUMNS, vals))
        rounds = sum(1 for k in stats if re.fullmatch(r"iter_\d+\.init_obj", k))
        print(f"{pkl.parent.name:6s} {row} {rounds:7d} {stats['total_time']:8.1f}")


if __name__ == "__main__":
    main(sys.argv[1])
