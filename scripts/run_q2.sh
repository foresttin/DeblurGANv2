#!/usr/bin/env bash
# Question 2: blur fixed at the 24 dB level (linear and trajectory), then sensor noise, inference only.
#   salt & pepper density 1/3/5 %, Gaussian sigma 5/10/15 (noise level 0 = the plain 24 dB condition, which
#   question 1 already evaluated for none / v2_mobilenet / v2_inception; median3 methods also run it here).
# Restored images are saved only for the 10 fixed example images.
#   bash scripts/run_q2.sh [method ...]   (default: none v2_mobilenet median3_v2_mobilenet)
#   optional: v2_inception median3_v2_inception
set -euo pipefail
P=${PYTHON:-/root/envs/deblurgan/bin/python}
NOISY=""
for b in linear traj; do for n in sp1 sp3 sp5 g5 g10 g15; do NOISY="$NOISY ${b}_24db+$n"; done; done
BASE="linear_24db traj_24db"
IDS=experiments/q1_data/example_ids.json
LOG=experiments/eval/logs
mkdir -p $LOG

run() {  # tag, conditions, extra args...
  local tag=$1 conds=$2; shift 2
  echo "start $tag $(date +%H:%M:%S)"
  $P scripts/evaluate.py --model_tag "$tag" --conditions $conds --save_ids $IDS "$@" > $LOG/q2_${tag}.log 2>&1
  echo "done  $tag $(date +%H:%M:%S)"
}

for m in ${@:-none v2_mobilenet median3_v2_mobilenet}; do
  case $m in
    none)                  run none "$NOISY" ;;
    v2_mobilenet)          run v2_mobilenet "$NOISY" --g_name fpn_mobilenet --weights weights/fpn_mobilenet.h5 ;;
    median3_v2_mobilenet)  run median3_v2_mobilenet "$BASE $NOISY" --pre median3 --g_name fpn_mobilenet \
                               --weights weights/fpn_mobilenet.h5 ;;
    v2_inception)          run v2_inception "$NOISY" --g_name fpn_inception --weights weights/fpn_inception.h5 ;;
    median3_v2_inception)  run median3_v2_inception "$BASE $NOISY" --pre median3 --g_name fpn_inception \
                               --weights weights/fpn_inception.h5 ;;
    *) echo "unknown method $m"; exit 1 ;;
  esac
done
