#!/bin/bash
set -euo pipefail
umask 077
cd "${RSI_WORKDIR:?set RSI_WORKDIR to a fresh host directory}"
r=${RSI_CONTAINER:?set RSI_CONTAINER}
d=${RSI_CONTAINER_DIR:?set RSI_CONTAINER_DIR}
name=${RSI_JOB:?set a unique RSI_JOB}
owner=${NPU_LOCK_ID:?set NPU_LOCK_ID}
model=${DS41_MODEL:?set DS41_MODEL to the container checkpoint path}
test "$(hostname)" = "${RSI_HOST:?set RSI_HOST}"
docker exec -w "$d" "$r" bash -ec 'test ! -e finished && test ! -e stop && test ! -e run.log && test -f run.sh && test -d results'
exec 8>v3.lock
flock -n 8 || exit 21
owns(){ npu-lock status |grep '^Active Lease'|grep -Fq "$name (id=$owner,"; }
idle(){ timeout 20 docker exec "$r" npu-smi info >v3.before && test "$(grep -c 'No running processes found in NPU' v3.before)" = 8 && test "$(grep -c 'Ascend950DT.*OK' v3.before)" = 8; }
cleanup(){
  if owns;then npu-lock release --name "$name";fi
  date -Is >v3.closed
}
echo "QUEUED $(date -Is)"
ttl=${RSI_TTL:-7200}
[[ "$ttl" =~ ^[1-9][0-9]*$ ]] && ((ttl>=360)) || exit 26
npu-lock acquire --id "$owner" --name "$name" --ttl "$ttl" --min-idle 8 >v3.lease 2>&1
owns || exit 22
trap cleanup EXIT
end=$(($(date +%s)+ttl-90))
echo "LEASE $(date -Is)"
for i in {1..10}; do idle && break; sleep 6;done
idle || { echo BUSY; exit 24; }
owns || exit 25
docker exec -w "$d" -e END="$end" -e DS41_MODEL="$model" \
  -e RSI_MINDIE="${RSI_MINDIE:-0}" -e RSI_MEMORY="${RSI_MEMORY:-}" \
  -e RSI_REVIEWERS="${RSI_REVIEWERS:-}" -e RSI_INCREMENTAL="${RSI_INCREMENTAL:-1}" \
  -e RSI_ANALYST="${RSI_ANALYST:-}" -e RSI_TOKEN_BUDGET="${RSI_TOKEN_BUDGET:-0}" \
  -e RSI_DISTRIBUTED="${RSI_DISTRIBUTED:-1}" -e RSI_CALIBRATE="${RSI_CALIBRATE:-1}" \
  -e RSI_SCALE_LENGTHS="${RSI_SCALE_LENGTHS-auto}" \
  -e RSI_AIC_METRICS="${RSI_AIC_METRICS-PipeUtilization}" -e RSI_HARDWARE_ID="${RSI_HARDWARE_ID:-}" \
  -e RSI_GOAL="${RSI_GOAL:-}" -e RSI_FOCUS="${RSI_FOCUS:-}" -e RSI_STRICT_FOCUS="${RSI_STRICT_FOCUS:-0}" \
  -e RSI_KV_REUSE="${RSI_KV_REUSE:-auto}" -e RSI_PREFIX_DIR="${RSI_PREFIX_DIR:-}" \
  -e RSI_CODER="${RSI_CODER:-}" -e RSI_ROUNDS="${RSI_ROUNDS:-20}" -e RSI_LENGTH="${RSI_LENGTH:-}" \
  -e RSI_SITES="${RSI_SITES:-}" -e RSI_AGENT="${RSI_AGENT:-0}" -e RSI_CASE_LIMIT="${RSI_CASE_LIMIT:-10}" \
  -e RSI_MAX_WAIT="${RSI_MAX_WAIT:-240}" -e RSI_TARGET_MS="${RSI_TARGET_MS:-1}" \
  -d "$r" bash -c 'timeout -k 30 "$((END-$(date +%s)))" bash run.sh >run.log 2>&1;echo $? >finished'
trap - EXIT
while ! docker exec -w "$d" "$r" test -e finished;do
  if ! owns || [ "$(date +%s)" -ge "$end" ];then
    docker exec -w "$d" "$r" touch stop
    sleep 34
    break
  fi
  docker exec "$r" npu-smi info |awk -v t="$(date +%s)" '/Ascend950DT|NA +\|/ {print t,$0}' >>v3.smi || true
  sleep 15
done
if docker exec -w "$d" "$r" test -e finished;then cleanup;fi
docker cp "$r:$d/results" v3-results
docker cp "$r:$d/run.log" v3.run.log
echo "END $(date -Is)"
