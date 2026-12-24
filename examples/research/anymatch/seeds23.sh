#!/bin/bash
# langres on all nine targets, seeds 2 and 3, after the running chain has ended. In anymatch/step2:
#   setsid nohup ./seeds23.sh <pid of chain.sh> > seeds23.log 2>&1 &
# A run that fails does not stop the others; it is tried once more at the end. Runs of seed 1 that
# are missing when the chain ends come first. Stop between two runs with: touch STOP_LIBRARY
cd "$(dirname "$0")" || exit 1
. ../../env.sh
export PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 PYTHONPATH=code/src:code
while kill -0 "$1" 2>/dev/null; do sleep 5; done
echo "$(date '+%F %T') chain ended"
runs=()
for seed in 1 2 3; do
  for target in ABT AMGO BEER DBAC DBGO FOZA ITAM WAAM WDC; do runs+=("full__${target}__s$seed"); done
done
for try in 1 2; do
  for run in "${runs[@]}"; do
    [ -f "out/$run.json" ] && continue
    [ -f STOP_LIBRARY ] && { echo "STOPPED before $run"; exit 0; }
    flock ../../gpu.lock timeout 5400 .venv/bin/python -m examples.research.anymatch.library_run "$run" \
      --box library --out out >> "logs/$run.log" 2>&1
    code=$?
    [ $code -eq 0 ] && echo "$(date '+%F %T') $run done" || echo "$(date '+%F %T') try $try FAILED $run, exit code $code"
    sleep 10 # let the other users of the lock in
  done
done
for run in "${runs[@]}"; do [ -f "out/$run.json" ] || echo "MISSING $run"; done
echo DONE
