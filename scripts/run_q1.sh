#!/usr/bin/env bash
# Question 1: (restoration method) x (blur type x 5 strength levels), inference only.
# The sharp-image baseline (none / sharp) is already in results.csv from step 4.
# Restored images are saved only for the 10 fixed example images (experiments/q1_data/example_ids.json).
#   bash scripts/run_q1.sh [method ...]     (default: all methods below, in this order)
set -euo pipefail
P=${PYTHON:-/root/envs/deblurgan/bin/python}
CONDS="linear_28db traj_28db linear_26db traj_26db linear_24db traj_24db linear_22db traj_22db linear_20db traj_20db"
IDS=experiments/q1_data/example_ids.json
LOG=experiments/eval/logs
mkdir -p $LOG

run() {  # tag, extra args...
  local tag=$1; shift
  echo "start $tag $(date +%H:%M:%S)"
  $P scripts/evaluate.py --model_tag "$tag" --conditions $CONDS --save_ids $IDS "$@" > $LOG/q1_${tag}.log 2>&1
  echo "done  $tag $(date +%H:%M:%S)"
}

for m in ${@:-none v2_mobilenet v2_inception wiener_known rl_known}; do
  case $m in
    none)          run none ;;
    v2_mobilenet)  run v2_mobilenet --g_name fpn_mobilenet --weights weights/fpn_mobilenet.h5 ;;
    v2_inception)  run v2_inception --g_name fpn_inception --weights weights/fpn_inception.h5 ;;
    wiener_known)  run wiener_known --method wiener ;;
    rl_known)      run rl_known --method rl ;;
    *) echo "unknown method $m"; exit 1 ;;
  esac
done
