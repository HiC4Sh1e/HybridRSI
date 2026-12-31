#!/usr/bin/env bash
set -euo pipefail
: "${K7_RESULTS:?absolute directory with ax1229 and k7cache}" "${RSI_DEVICE_LOCK:?shared lock}" "${ASCEND_RT_VISIBLE_DEVICES:?idle TP8 group}"
[[ $ASCEND_RT_VISIBLE_DEVICES == 0,1,2,3,4,5,6,7 || $ASCEND_RT_VISIBLE_DEVICES == 8,9,10,11,12,13,14,15 ]]
export PYTHONPATH="$PWD" A3_CONTEXT=81920 A3_PREFILL_CHUNK=1024 K7_BATCH_PREFILL=1 K7_CACHE="$K7_RESULTS/k7cache" QUIET_DECODE=1
export K7_SHARD8=1 K7_COMMIT8=1 K7_SEED8=1 K7_BOUNDARY_GRAPH=1 K7_JOURNAL8=1 ENGRAM_WKV6=1 DIRECT_LEADER=1
export JOINT_TP8=1 WO_B_TP8=1 SHARED_GATE_TP8=1 WO_A_TP8=1 QUERY_TP8=1
export K7_MARKOV7=0 K7_ROTATE7=0 K7_VERIFY_SEED8=0 K7_FABRIC8=0 K7_ATTN_GRAPH=0
unset RSI_PROJECT_SHA256
export RSI_OUTPUT="$(mktemp)"
trap 'rm -f "$RSI_OUTPUT"' EXIT
python -u "$(dirname "$0")/validate.py" --tokens 129 --ignore-eos --prompt-ids "$K7_RESULTS/ax1229/ax0.json" \
  --cache-gib 24 --resident16 --dspark --draft-width 7 --draft-cache --hc-graph --fp4-moe --expert-graph --fast-draft \
  --draft-chain --resident-target40 --target-tp8 --kernel-tp8-input --target-hc6 --target40-whole --target40-cursor --query-tp8 >&2
cat "$RSI_OUTPUT"
