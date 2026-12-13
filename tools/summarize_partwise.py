"""Compare part-wise ResFit runs (tools/partwise_resfit.py) with whole-shape ResFit.

Usage: python tools/summarize_partwise.py [--base outputs/superfit_default] [--runs outputs/partwise_resfit]
All metrics are SuperFit's own eval_shape metrics, against the same whole-shape target in SuperFit's
frame. Baseline numbers come from final_content.pkl written by scripts/mesh_to_assembly.py.
"""
import argparse
import json
import pickle
from pathlib import Path

COLS = [("IoU@128", "iou@128", "{:.4f}"), ("BiSurfIoU", "bi_directional_surface_iou", "{:.4f}"),
        ("CD@2048", "CD_AVG@2048", "{:.4f}"), ("#prims", "n_prims", "{:.0f}"), ("#params", "n_params", "{:.0f}"),
        ("overlap", "overlap_amount", "{:.3f}")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", nargs="+", default=["outputs/superfit_default:whole",
                                                  "outputs/superfit_less_parsimony:whole-lessparsim"],
                   help="whole-shape result dirs as DIR[:label]")
    p.add_argument("--runs", default="outputs/partwise_resfit")
    a = p.parse_args()
    rows = []
    order = {}
    for i, spec in enumerate(a.base):
        base, _, label = spec.partition(":")
        label = label or Path(base).name
        order[label] = i
        for pkl in sorted(Path(base).glob("*/final_content.pkl")):
            st = pickle.load(open(pkl, "rb"))
            ev = {k.split(".")[-1]: v for k, v in st.items() if k.startswith("evaluation.evaluation.")}
            rows.append((pkl.parent.name, label, ev, float(st["total_time"]), ""))
    for js in sorted(Path(a.runs).glob("*/summary.json")):
        s = json.load(open(js))
        if "evaluation" not in s:
            continue
        per_part = " ".join(str(q.get("n_prims", "-")) for q in s["parts"])
        rows.append((s["shape"], f"K{s['K']} " + js.parent.name.split(f"_K{s['K']}_")[1], s["evaluation"], s["total_time_s"], per_part))
    rows.sort(key=lambda r: (r[0], order.get(r[1], len(order)), int(r[1].split()[0][1:]) if r[1] not in order else 0, r[1]))
    head = f"{'shape':6s} {'run':18s} " + " ".join(f"{h:>9s}" for h, _, _ in COLS) + f" {'time[s]':>8s}  prims/part"
    print(head)
    prev = None
    for shape, run, ev, t, per_part in rows:
        if prev is not None and shape != prev:
            print()
        prev = shape
        vals = " ".join(f"{fmt.format(float(ev[k])):>9s}" for _, k, fmt in COLS)
        print(f"{shape:6s} {run:18s} {vals} {t:8.0f}  {per_part}")


if __name__ == "__main__":
    main()
