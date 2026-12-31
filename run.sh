#!/bin/bash
set -eu
export PYTHONPATH="$PWD/v3:$PWD/infer:$PWD/tpot:${PYTHONPATH:-}" TPOT41_ROOT="$PWD/tpot"
export RESULTS="$PWD/results" DS41_MODEL="${DS41_MODEL:?set DS41_MODEL}"
export OMP_NUM_THREADS=4 ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
python -m hybridrsi doctor --probe
if [ "${RSI_AGENT:-0}" = 1 ] && [ -z "${RSI_CODER:-}" ]; then
    exec python -u v3/campaign.py
fi
exec python -m hybridrsi evolve --engine ds41 --agent "${RSI_CODER:-current}" \
    --rounds "${RSI_ROUNDS:-20}" --seconds "$((END-$(date +%s)))"
