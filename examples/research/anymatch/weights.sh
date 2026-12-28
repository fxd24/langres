#!/bin/bash
# Train again the langres runs whose weights were not kept (before 2026-12-24, 18:00).
# usage, in anymatch/step2: nohup setsid ./weights.sh > weights.log 2>&1 &    stop: touch STOP_WEIGHTS
# Results go to out_weights/, so the scores of the comparison stay as they were.
cd "$(dirname "$0")" || exit 1
. ../../env.sh
export PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 PYTHONPATH=code/src:code
for run in full__ABT__s1 full__AMGO__s1 full__BEER__s1 full__DBAC__s1; do
  [ -f "out_weights/$run.json" ] && continue
  [ -f STOP_WEIGHTS ] && { echo "STOPPED before $run"; exit 0; }
  flock ../../gpu.lock timeout 5400 .venv/bin/python -m examples.research.anymatch.library_run "$run" \
    --box library --out out_weights >> "logs/weights_$run.log" 2>&1 &&
    echo "$(date +%T) $run done" || echo "$(date +%T) FAILED $run"
  sleep 10 # let the other users of the lock in
done
echo DONE
