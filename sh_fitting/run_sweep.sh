#!/bin/bash
# Sweep over the 5 reference shapes: default (L=3), L=4, joint refinement, ablations.
# Usage: ./run_sweep.sh [tag ...]   (default: all)
cd "$(dirname "$0")"
source ../.venv/bin/activate
LOG=../outputs/sh_fitting/logs; mkdir -p $LOG
declare -A ARGS=(
  [default]=""
  [L4]="--L 4"
  [refine]="--refine"
  [L4_refine]="--L 4 --refine"
  [no_split_K8]="--fixed_K 8"
  [geometric_only]="--geometric_only"
  [iou_only]="--cov_threshold 0"
  [random_init_K8]="--fixed_K 8 --init random"
)
TAGS=${@:-default L4 refine L4_refine no_split_K8 geometric_only iou_only random_init_K8}
for tag in $TAGS; do
  for s in dog hand pot sofa rod; do
    python run.py --shape $s --tag $tag ${ARGS[$tag]} --no_prim_meshes > $LOG/${s}_${tag}.log 2>&1 || echo "FAILED $s $tag"
    grep "\[run\] $s $tag" $LOG/${s}_${tag}.log | sed 's/ -> .*//'
  done
done
python summarize.py > /dev/null
