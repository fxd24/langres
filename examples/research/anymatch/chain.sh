#!/bin/bash
# The order on the GPU: research seeds 1 to 3, langres on ABT and AMGO, and only if that first
# check passes langres on the other seven targets, then the ablations. In anymatch/:
#   setsid nohup ./chain.sh > chain.log 2>&1 &
# Stop between two runs with: touch STOP step2/STOP_LIBRARY
cd "$(dirname "$0")" || exit 1
all() { # folder, then runs: are all results there?
  folder=$1; shift
  for run in "$@"; do [ -f "$folder/$run.json" ] || { echo "$(date +%T) CHAIN STOPPED: no $folder/$run.json"; exit 1; }; done
}
mapfile -t full < <(grep '^full__' runs_seed3_first.txt)
printf '%s\n' "${full[@]}" > runs_full.txt
./queue.sh runs_full.txt
all out "${full[@]}"

step2/library_queue.sh full__ABT__s1 full__AMGO__s1
all step2/out full__ABT__s1 full__AMGO__s1
results=step2/code/examples/research/anymatch/results
mkdir -p $results/runs $results/library
cp out/full__*.json $results/runs/
cp step2/out/full__*.json $results/library/
(cd step2/code && PYTHONPATH=src:. ../.venv/bin/python -m examples.research.anymatch.compare > ../compare.log 2>&1)
grep -q '^- First check, ABT and AMGO: yes$' step2/compare.log ||
  { echo "$(date +%T) CHAIN STOPPED: the first check did not pass"; exit 1; }
echo "$(date +%T) first check passed"

mapfile -t seed1 < <(grep '^full__.*__s1$' runs_seed3_first.txt)
step2/library_queue.sh "${seed1[@]}"
all step2/out "${seed1[@]}"
./queue.sh runs_seed3_first.txt
