#!/bin/bash
# RQ3 analysis chain after the inference (scripts/run_rq3.py). Each step's wall time goes to
# experiments/rq3/analysis_times.csv (step,seconds,exit_code). Stops at the first failing step.
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-/root/envs/deblurgan/bin/python}
LOG=experiments/rq3/analysis_times.csv
echo "step,seconds,exit_code" > $LOG
run() {
  local s=$(date +%s.%N)
  "$PY" "$@"
  local rc=$?
  local e=$(date +%s.%N)
  echo "$1,$(python3 -c "print(round($e-$s,1))"),$rc" >> $LOG
  [ $rc -eq 0 ] || { echo "FAILED: $*"; exit $rc; }
}
run scripts/rq3_config.py
run scripts/rq3_object_level.py
run scripts/rq3_metrics.py
run scripts/rq3_stats.py
run scripts/rq3_flip.py
run scripts/rq3_figures.py
run scripts/rq3_examples.py
run scripts/rq3_ai_candidates.py
run scripts/rq3_ai_run.py --pipeline_test
run scripts/make_rq3_results_md.py
run scripts/rq3_numcheck.py
cat $LOG
