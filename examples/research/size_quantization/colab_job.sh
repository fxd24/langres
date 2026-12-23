#!/bin/bash
# Run a Python script on a rented Colab GPU or TPU and always give the machine back.
#   colab_job.sh T4|L4|A100|G4|V5E1|V6E1 MAX_MINUTES SCRIPT LOG [script args...]
# Needs the `colab` tool and a login (`colab usage`). The script runs detached, because a long
# or large `colab exec` can lose its connection. It must print "ALL DONE" at the end.
set -u
gpu=$1 minutes=$2 script=$3 log=$4; shift 4
name="langres-$(echo "$gpu" | tr 'A-Z' 'a-z')-$$"
trap 'colab stop -s "$name"; colab usage; colab sessions' EXIT
case $gpu in V*) kind=--tpu ;; *) kind=--gpu ;; esac
colab new -s "$name" $kind "$gpu" || exit 1
colab upload -s "$name" "$script" /content/job.py || exit 1
echo "import subprocess; subprocess.Popen('nohup python -u /content/job.py $* > /content/log 2>&1 &', shell=True)" |
  colab exec -s "$name" --timeout 60 || exit 1
end=$((SECONDS + minutes * 60))
while [ $SECONDS -lt $end ]; do
  sleep 45
  colab download -s "$name" /content/log "$log" > /dev/null 2>&1
  echo "print('alive')" | colab exec -s "$name" --timeout 60 > /dev/null 2>&1
  [ -f "$log.price" ] || colab usage > "$log.price"
  grep -q "ALL DONE" "$log" 2> /dev/null && break
done
