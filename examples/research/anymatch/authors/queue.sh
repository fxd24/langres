#!/bin/bash
# Train the nine models with the authors' code, one after another, on the shared GPU box.
# usage, next to run.py: nohup ./queue.sh SEED > queue.log 2>&1 &    stop between two runs: touch STOP
cd "$(dirname "$0")" || exit 1
. ../env.sh
export HF_HOME=$PWD/../hf HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
mkdir -p logs out
for target in abt amgo waam foza beer itam dbac dbgo wdc; do
  run=${target}__s$1
  [ -f "out/$run/test.json" ] && continue
  [ -f STOP ] && { echo "STOPPED before $run"; exit 0; }
  flock ../gpu.lock .venv/bin/python run.py repo work "$target" "$1" out > "logs/$run.log" 2>&1 ||
    { echo "$(date +%T) QUEUE STOPPED: $run failed"; exit 1; }
  echo "$(date +%T) $(grep ^RESULT "logs/$run.log")"
  sleep 10 # let another user of the lock in
done
echo DONE
