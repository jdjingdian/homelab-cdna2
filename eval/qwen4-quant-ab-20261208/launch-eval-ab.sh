#!/usr/bin/env bash
set -euo pipefail
MODE="${1:?Usage: launch-eval-ab.sh w8a8|moe4}"
case "$MODE" in
  w8a8)
    MODEL=/mnt/qnap/llm-models/Qwen4-35B-A3B/local-Qwen4-35B-A3B-W8A8-INT8
    LOGF=/tmp/sglang-eval-ab-w8a8.log
    ;;
  moe4)
    MODEL=/mnt/qnap/llm-models/Qwen4-35B-A3B/local-Qwen4-35B-A3B-MoE4-Dense8
    LOGF=/tmp/sglang-eval-ab-moe4.log
    ;;
  *)
    echo "Unknown mode: $MODE" >&2
    exit 2
    ;;
esac

pkill -f '[s]glang.launch_server' || true
sleep 2
pkill -9 -f '[s]glang::scheduler' 2>/dev/null || true
sleep 2

VENV=/home/magicdian/sglang-rocm102
source "$VENV/bin/activate"
unset SGLANG_USE_AITER SGLANG_USE_AITER_UNIFIED_ATTN AITER_FLYDSL_FORCE
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export SGLANG_CACHE_DIR=/home/magicdian/.cache/sglang-rocm102
export TRITON_DEFAULT_FP_FUSION=1
export SGLANG_ROCM_MUSE_DFLASH_FUSED_CONV=1
export PYTORCH_TUNABLEOP_ENABLED=1
export PYTORCH_TUNABLEOP_TUNING=0
export PYTORCH_TUNABLEOP_FILENAME=/mnt/qnap/llm-resources/mi210-sglang-work/tunableop_rocm102_200w.csv

ROCM_ROOT=$("$VENV/bin/rocm-sdk" path --root)
export ROCM_HOME="$ROCM_ROOT"
export ROCM_PATH="$ROCM_ROOT"
export HIP_PATH="$ROCM_ROOT"
export PATH="$ROCM_ROOT/bin:$VENV/bin:$PATH"

mkdir -p /tmp/sglang-run
cd /tmp/sglang-run
setsid nohup "$VENV/bin/python" -m sglang.launch_server \
  --model-path "$MODEL" \
  --served-model-name Qwen4-35B-A3B \
  --trust-remote-code \
  --disable-multimodal \
  --tp-size 1 \
  --context-length 262656 \
  --chunked-prefill-size 8192 \
  --attention-backend triton \
  --linear-attn-backend triton \
  --mem-fraction-static 0.89 \
  --disable-radix-cache \
  --ple-offload-embedding \
  --ple-offload-backend pinned \
  --cuda-graph-max-bs-decode 4 \
  --max-running-requests 4 \
  --reasoning-parser auto \
  --tool-call-parser auto \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path /mnt/qnap/llm-models/Qwen4-35B-A3B/RadixArk-Qwen4-35B-A3B-DFlash2-draft \
  --speculative-dflash-block-size 8 \
  --speculative-draft-kv-cache-dtype bf16 \
  --speculative-use-block-verification \
  --host 127.0.0.1 \
  --port 30000 < /dev/null > "$LOGF" 2>&1 &
echo $! > /tmp/sglang-eval-ab.pid
echo "Launched MODE=$MODE PID=$! LOGF=$LOGF"
