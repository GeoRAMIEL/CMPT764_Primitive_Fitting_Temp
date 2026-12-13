"""Table of SH-primitive runs vs ResFit baselines (all SuperFit eval_shape metrics, same target).

  python summarize.py [--runs ../outputs/sh_fitting] [--out ../outputs/sh_fitting/summary.txt]

#floats: number of stored floats. Ours: 9 + (L+1)^2 - 4 per primitive. ResFit: SuperFit's n_params / 4
(its get_param_cost counts 4 per float). Baseline rows read final_content.pkl (scripts/mesh_to_assembly.py)
and, for part-wise ResFit, outputs/partwise_resfit/*/summary.json.
"""
import argparse
import json
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COLS = [("IoU@128", "iou@128", "{:.4f}"), ("BiSurfIoU", "bi_directional_surface_iou", "{:.4f}"),
        ("CD@2048", "CD_AVG@2048", "{:.4f}"), ("#prims", "n_prims", "{:.0f}"), ("#floats", "n_floats", "{:.0f}"),
        ("overlap", "overlap_amount", "{:.3f}")]


def baseline_rows():
    rows = []
    for d, label in [("superfit_default", "ResFit"), ("superfit_less_parsimony", "ResFit-lessparsim")]:
        for pkl in sorted((ROOT / "outputs" / d).glob("*/final_content.pkl")):
            st = pickle.load(open(pkl, "rb"))
            ev = {k.split(".")[-1]: v for k, v in st.items() if k.startswith("evaluation.evaluation.")}
            ev["n_floats"] = float(ev["n_params"]) / 4
            rows.append((pkl.parent.name, label, ev, float(st["total_time"])))
    for js in sorted((ROOT / "outputs" / "partwise_resfit").glob("*_dontcare/summary.json")):
        s = json.load(open(js))
        if "evaluation" in s:
            ev = dict(s["evaluation"])
            ev["n_floats"] = float(ev["n_params"]) / 4
            rows.append((s["shape"], f"ResFit-partwise-K{s['K']}", ev, s["total_time_s"]))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default=str(ROOT / "outputs" / "sh_fitting"))
    p.add_argument("--out", default=str(ROOT / "outputs" / "sh_fitting" / "summary.txt"))
    p.add_argument("--no_baselines", action="store_true")
    a = p.parse_args()
    rows = [] if a.no_baselines else baseline_rows()
    for js in sorted(Path(a.runs).glob("*/summary.json")):
        s = json.load(open(js))
        tag = js.parent.name[len(s["shape"]) + 1:]
        rows.append((s["shape"], f"SH-{tag}", s["evaluation"], s["timing"]["total_fit_s"]))
    rows.sort(key=lambda r: (r[0], not r[1].startswith("ResFit"), r[1]))
    lines = [f"{'shape':6s} {'run':24s} " + " ".join(f"{h:>9s}" for h, _, _ in COLS) + f" {'time[s]':>8s}"]
    prev = None
    for shape, run, ev, t in rows:
        if prev is not None and shape != prev:
            lines.append("")
        prev = shape
        vals = " ".join(f"{fmt.format(float(ev[k])):>9s}" if k in ev else f"{'-':>9s}" for _, k, fmt in COLS)
        lines.append(f"{shape:6s} {run:24s} {vals} {t:8.0f}")
    txt = "\n".join(lines)
    print(txt)
    Path(a.out).write_text(txt + "\n")


if __name__ == "__main__":
    main()
