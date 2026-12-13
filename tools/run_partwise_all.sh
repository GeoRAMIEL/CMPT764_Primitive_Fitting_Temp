#!/bin/bash
# Batch driver for tools/partwise_resfit.py (our code). Run from the project root.
cd "$(dirname "$0")/../superfit"
source ../.venv/bin/activate
for K in 4 8; do  # (v2 mask: rerun dontcare only)
  for mode in dontcare; do
    for shape in rod pot hand dog sofa; do
      out=../outputs/partwise_resfit/${shape}_K${K}_${mode}
      if [ -f "$out/summary.json" ] && grep -q '"evaluation"' "$out/summary.json"; then continue; fi
      mkdir -p "$out"
      python ../tools/partwise_resfit.py --shape $shape --K $K --mode $mode --out "$out" > "$out/run.log" 2>&1
      echo "$(date +%T) $shape K$K $mode exit $? : $(grep '\[partwise\] .*IoU' "$out/run.log" | sed 's/.*INFO - //')"
    done
  done
done
