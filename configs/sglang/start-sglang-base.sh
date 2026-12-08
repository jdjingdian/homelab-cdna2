#!/bin/bash
set -e
unset SGLANG_USE_AITER SGLANG_USE_AITER_UNIFIED_ATTN AITER_FLYDSL_FORCE
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export SGLANG_CACHE_DIR=/home/magicdian/.cache/sglang-rocm102
export TRITON_DEFAULT_FP_FUSION=1
VENV=/home/magicdian/sglang-rocm102
ROCM_ROOT=$($VENV/bin/rocm-sdk path --root)
export ROCM_HOME=$ROCM_ROOT
export ROCM_PATH=$ROCM_ROOT
export HIP_PATH=$ROCM_ROOT
export PATH="$ROCM_ROOT/bin:$VENV/bin:$PATH"

cd /tmp/sglang-run
LOGF=${LOGF:-/tmp/sglang-gate0.log}
MEM_FRAC=${MEM_FRAC:-0.85}
CTX=${CTX:-262144}
MAX_BS=${MAX_BS:-8}
CHUNK=${CHUNK:-8192}
MODEL=${MODEL:-/mnt/qnap/llm-models/Qwen4-35B-A3B/local-Qwen4-35B-A3B-W8A8-INT8}
EXTRA="${EXTRA_ARGS:-}"

echo "Launching SGLang Gate 0 -> $LOGF (MODEL=$MODEL CTX=$CTX MEM=$MEM_FRAC CHUNK=$CHUNK MAX_BS=$MAX_BS)"
setsid nohup $VENV/bin/python -m sglang.launch_server   --model-path "$MODEL"   --served-model-name Qwen4-35B-A3B   --trust-remote-code   --disable-multimodal   --tp-size 1   --context-length "$CTX"   --chunked-prefill-size "$CHUNK"   --attention-backend triton   --linear-attn-backend triton   --mem-fraction-static "$MEM_FRAC"   --disable-radix-cache   --ple-offload-embedding   --ple-offload-backend pinned   --cuda-graph-max-bs-decode "$MAX_BS"   --max-running-requests 8   --host 127.0.0.1   --port 30000   $EXTRA < /dev/null > "$LOGF" 2>&1 &
echo $! > /tmp/sglang-gate0.pid
echo "PID=$!"
