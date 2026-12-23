#!/bin/bash
# Run the listed runs one after another on the GPU box, sharing the GPU through a lock.
# usage: setsid nohup ./queue.sh runs.txt > queue.log 2>&1 &
cd "$(dirname "$0")" || exit 1
. ../env.sh
export PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p out logs
while read -r run; do
  failures=0
  while [ ! -f "out/$run.json" ]; do
    [ -f STOP ] && { echo "STOPPED before $run"; exit 0; }
    flock ../gpu.lock ../.venv-more/bin/python train.py "$run" >> "logs/$run.log" 2>&1
    code=$?
    if [ $code -ne 0 ] && [ $code -ne 75 ]; then
      failures=$((failures + 1))
      echo "$(date +%T) $run failed with $code ($failures)"
      [ $failures -ge 3 ] && break
      sleep 60
    fi
    sleep 5 # let the other user of the lock in
  done
  [ -f "out/$run.json" ] && echo "$(date +%T) $run done"
done < "$1"
echo DONE
