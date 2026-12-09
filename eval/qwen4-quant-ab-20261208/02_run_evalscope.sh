#!/usr/bin/env bash
set -euo pipefail
TAG="${1:?Usage: 02_run_evalscope.sh <w8a8|moe4>}"
OUT_ROOT="/mnt/qnap/llm-resources/mi210-sglang-work/eval-ab/${TAG}/evalscope"
mkdir -p "$OUT_ROOT"
EV="/home/magicdian/evalscope-venv/bin/evalscope"
API_URL="http://127.0.0.1:30000/v1"
MODEL="Qwen4-35B-A3B"

echo "=== [EvalScope:$TAG] 1/4 HumanEval (full 164, max_tokens=4096, bs=4) ==="
"$EV" eval \
  --model "$MODEL" \
  --api-url "$API_URL" \
  --api-key EMPTY \
  --eval-type openai_api \
  --datasets humaneval \
  --dataset-hub modelscope \
  --eval-batch-size 4 \
  --seed 42 \
  --timeout 600 \
  --generation-config '{"temperature": 0.0, "top_p": 1.0, "max_tokens": 4096, "seed": 42}' \
  --work-dir "$OUT_ROOT/humaneval" \
  --no-timestamp

echo "=== [EvalScope:$TAG] 2/4 IFEval (limit=200, max_tokens=4096, bs=4) ==="
"$EV" eval \
  --model "$MODEL" \
  --api-url "$API_URL" \
  --api-key EMPTY \
  --eval-type openai_api \
  --datasets ifeval \
  --dataset-hub modelscope \
  --limit 200 \
  --eval-batch-size 4 \
  --seed 42 \
  --timeout 600 \
  --generation-config '{"temperature": 0.0, "top_p": 1.0, "max_tokens": 4096, "seed": 42}' \
  --work-dir "$OUT_ROOT/ifeval" \
  --no-timestamp

echo "=== [EvalScope:$TAG] 3/4 MATH-500 (limit=100, max_tokens=8192, bs=4) ==="
"$EV" eval \
  --model "$MODEL" \
  --api-url "$API_URL" \
  --api-key EMPTY \
  --eval-type openai_api \
  --datasets math_500 \
  --dataset-hub modelscope \
  --limit 100 \
  --eval-batch-size 4 \
  --seed 42 \
  --timeout 600 \
  --generation-config '{"temperature": 0.0, "top_p": 1.0, "max_tokens": 8192, "seed": 42}' \
  --work-dir "$OUT_ROOT/math_500" \
  --no-timestamp

echo "=== [EvalScope:$TAG] 4/4 C-Eval (limit=3 per 52 subjects = 156 items, max_tokens=4096, bs=4) ==="
"$EV" eval \
  --model "$MODEL" \
  --api-url "$API_URL" \
  --api-key EMPTY \
  --eval-type openai_api \
  --datasets ceval \
  --dataset-hub modelscope \
  --limit 3 \
  --eval-batch-size 4 \
  --seed 42 \
  --timeout 600 \
  --generation-config '{"temperature": 0.0, "top_p": 1.0, "max_tokens": 4096, "seed": 42}' \
  --work-dir "$OUT_ROOT/ceval" \
  --no-timestamp

echo "=== [EvalScope:$TAG] ALL 4 BENCHMARKS COMPLETE ==="
