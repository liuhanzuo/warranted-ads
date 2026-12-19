#!/bin/bash
# usage: submit.sh <sweep> <nshards> [cpus]
set -e
export ML_URL=https://ml.xiaoaojianghu.fun/clusters/einsia-b300 ML_TOKEN_FILE=/var/run/ml/token
SWEEP=$1; NS=$2; CPU=${3:-32}
ROOT=/home/desynchronize_agent/marl
FROZEN=$ROOT/frozen/$SWEEP-$(date +%m%d%H%M)
mkdir -p $FROZEN && cp $ROOT/*.py $FROZEN/      # each sweep runs on a frozen copy of the code
echo "code frozen at $FROZEN"
for i in $(seq 0 $((NS-1))); do
  NAME="rr-${SWEEP}-${i}"
  NAME=$(echo "$NAME" | tr '_.' '--' | cut -c1-40)
  cat > /tmp/job_$NAME.json <<JSON
{"name": "$NAME", "nodes": 1, "gpus": 0, "cpu": $CPU, "memory_gib": 64, "scratch_gib": 50, "retries": 1,
 "command": ["bash", "-lc", "cd $FROZEN && python3 -c 'import numpy; print(numpy.__version__)' && python3 sweep.py --sweep $SWEEP --shard $i --nshards $NS --procs $CPU --outdir $ROOT/results/$SWEEP"]}
JSON
  curl -s -m 30 -X POST -H "Authorization: Bearer $(cat $ML_TOKEN_FILE)" -H "Content-Type: application/json" \
    $ML_URL/api/v1/jobs --data @/tmp/job_$NAME.json | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d.get("name"), d.get("state"), d.get("error",""), d.get("hints",""))'
done
