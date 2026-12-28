#!/bin/bash
# Run the listed runs one after another on the GPU box, sharing the GPU through a lock.
# usage: setsid nohup ./queue.sh runs.txt > queue.log 2>&1 &
cd "$(dirname "$0")" || exit 1
. ../env.sh
export PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p out logs
while read -r run; do
  while [ ! -f "out/$run.json" ]; do
    [ -f STOP ] && { echo "STOPPED before $run"; exit 0; }
    flock ../gpu.lock ../.venv-more/bin/python train.py "$run" >> "logs/$run.log" 2>&1
    code=$?
    if [ $code -ne 0 ] && [ $code -ne 75 ]; then # 75: chunk is over, go on
      grep -q OutOfMemoryError "logs/$run.log" && why="out of GPU memory" || why="exit code $code"
      echo "$(date +%T) QUEUE STOPPED: $run failed, $why"
      exit 1
    fi
    sleep 5 # let the other user of the lock in
  done
  echo "$(date +%T) $run done"
done < "$1"
echo DONE
