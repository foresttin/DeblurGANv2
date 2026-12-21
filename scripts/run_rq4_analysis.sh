#!/bin/bash
# RQ4 analysis chain after the inference (scripts/run_rq4.py). Each step's wall time goes to
# experiments/rq4/analysis_times.csv (step,seconds,exit_code). Stops at the first failing step.
# rq4_latency.py refuses to run unless the GPU is idle (plan section 7); set SKIP_LATENCY=1 to keep the existing
# experiments/rq4/latency results (e.g. when only the documents are rebuilt).
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-/root/envs/deblurgan/bin/python}
LOG=experiments/rq4/analysis_times.csv
# with SKIP_LATENCY=1 the earlier latency row is kept (the measurement itself is not repeated)
LAT_ROW=""
if [ "${SKIP_LATENCY:-0}" = "1" ] && [ -f $LOG ]; then LAT_ROW=$(grep '^scripts/rq4_latency.py,' $LOG | tail -1); fi
echo "step,seconds,exit_code" > $LOG
[ -n "$LAT_ROW" ] && echo "$LAT_ROW" >> $LOG
run() {
  local s=$(date +%s.%N)
  "$PY" "$@"
  local rc=$?
  local e=$(date +%s.%N)
  echo "$1,$(python3 -c "print(round($e-$s,1))"),$rc" >> $LOG
  [ $rc -eq 0 ] || { echo "FAILED: $*"; exit $rc; }
}
run scripts/rq4_object_level.py
[ "${SKIP_LATENCY:-0}" = "1" ] || run scripts/rq4_latency.py
run scripts/rq4_analysis.py
run scripts/rq4_figures.py
run scripts/rq4_examples.py
run scripts/make_rq4_results_md.py
run scripts/rq4_numcheck.py
cat $LOG
