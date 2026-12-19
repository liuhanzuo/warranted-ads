#!/bin/bash
# usage: llm_submit.sh <tag> <seed> '<json overrides>'   -> CPU job llm-<tag>-s<seed>, output results/llm/<tag>_s<seed>.json
set -e
export ML_URL=${ML_URL:-https://ml.xiaoaojianghu.fun/clusters/einsia-b300} ML_TOKEN_FILE=${ML_TOKEN_FILE:-/var/run/ml/token}
TAG=$1; SEED=$2; OV=$3
HERE=$(cd "$(dirname "$0")" && pwd)
FZ=$HERE/frozen/llm-$(date +%m%d%H%M); mkdir -p "$FZ" "$HERE/results/llm"; cp "$HERE/llm_relay.py" "$HERE/llm_relay2.py" "$HERE/route_relay.py" "$FZ/"
J=$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); d['seed']=int(sys.argv[2]); print(json.dumps(d))" "$OV" "$SEED")
CMD="cd $FZ && pip install -q --user transformers peft accelerate 2>&1 | tail -1; TORCH_THREADS=32 OMP_NUM_THREADS=32 python3 ${SCRIPT:-llm_relay.py} --out $HERE/results/llm/${TAG}_s${SEED}.json --json '$J'"
python3 - "$TAG" "$SEED" "$CMD" > /tmp/llmjob.json <<'PY'
import json, sys
tag, seed, cmd = sys.argv[1:]
print(json.dumps({"name": f"llm-{tag}-s{seed}".replace("_", "-").replace(".", "")[:40], "nodes": 1, "gpus": 0, "cpu": 32,
                  "memory_gib": 64, "scratch_gib": 50, "retries": 1, "command": ["bash", "-lc", cmd]}))
PY
curl -s -m 30 -X POST -H "Authorization: Bearer $(cat $ML_TOKEN_FILE)" -H "Content-Type: application/json" \
  "$ML_URL/api/v1/jobs" --data @/tmp/llmjob.json | python3 -c "import json,sys; d=json.load(sys.stdin); print(d.get('name'), d.get('state'), d.get('error') or d.get('detail') or '')"
