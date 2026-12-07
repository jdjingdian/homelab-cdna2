#!/bin/bash
# E2E A/B driver for indexer scorer tile experiment #15 (200W).
# usage: ab15_bench.sh <arm> [all|32k|256k] [32kruns] [256kruns]
ARM=${1:?arm name}
MODE=${2:-all}
N32=${3:-3}
N256=${4:-3}
PY=/home/magicdian/vllm033/bin/python
BENCH=/home/magicdian/bench_qwen4_ctx.py
OUT=/tmp/ab15-${ARM}-out.txt
export LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib64 \
  ROCM_PATH=/opt/rocm HIP_PATH=/opt/rocm \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

memtemp() { rocm-smi -t 2>/dev/null | awk -F'): ' '/Sensor memory/{print int($2)}'; }

echo "=== ARM $ARM MODE $MODE start $(date -u +%H:%M:%S) ===" | tee -a "$OUT"
code=""
for i in $(seq 1 120); do
  code=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/health)
  [ "$code" = "200" ] && break
  sleep 10
done
echo "health=$code at $(date -u +%H:%M:%S)" | tee -a "$OUT"

run32() {
  echo "--- 32K $1 memtemp=$(memtemp)C $(date -u +%H:%M:%S)" | tee -a "$OUT"
  $PY "$BENCH" 32768 "ab15-${ARM}-$1-$(date +%s)" 32 2>&1 \
    | grep -E 'prefill_tok_s|ttft_s|prompt_tokens_local' | tee -a "$OUT"
}

if [ "$MODE" = "all" ] || [ "$MODE" = "32k" ]; then
  run32 warmup
  for r in $(seq 1 "$N32"); do run32 "32k-r$r"; done
fi

if [ "$MODE" = "all" ] || [ "$MODE" = "256k" ]; then
  for r in $(seq 1 "$N256"); do
    while :; do
      t=$(memtemp)
      [ "$t" -le 85 ] && break
      echo "cooling: memtemp=${t}C $(date -u +%H:%M:%S)" >> "$OUT"
      sleep 20
    done
    echo "--- 256K r$r memtemp=$(memtemp)C $(date -u +%H:%M:%S)" | tee -a "$OUT"
    $PY "$BENCH" 260000 "ab15-${ARM}-256k-r$r-$(date +%s)" 16 2>&1 \
      | grep -E 'prefill_tok_s|ttft_s|prompt_tokens_local' | tee -a "$OUT"
  done
fi
echo "=== ARM $ARM MODE $MODE done $(date -u +%H:%M:%S) ===" | tee -a "$OUT"
