#!/bin/bash
# Train the listed runs with langres on the GPU box. langres has no checkpoints, so one run
# keeps the lock until it is done. Stop between two runs with: touch STOP_LIBRARY
# usage, in anymatch/step2: setsid nohup ./library_queue.sh full__ABT__s1 ... > queue.log 2>&1 &
cd "$(dirname "$0")" || exit 1
. ../../env.sh
export PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 PYTHONPATH=code/src:code
mkdir -p logs
for run in "$@"; do
  [ -f STOP_LIBRARY ] && { echo "STOPPED before $run"; exit 0; }
  flock ../../gpu.lock .venv/bin/python -m examples.research.anymatch.library_run "$run" \
    --box library --out out >> "logs/$run.log" 2>&1 ||
    { echo "$(date +%T) QUEUE STOPPED: $run failed"; exit 1; }
  echo "$(date +%T) $run done"
  sleep 5 # let the other users of the lock in
done
echo DONE
