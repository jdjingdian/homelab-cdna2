#!/usr/bin/env bash
set -euo pipefail
WORK=/mnt/qnap/llm-resources/mi210-sglang-work
MODEL=/mnt/qnap/llm-models/Qwen4-35B-A3B/local-Qwen4-35B-A3B-MoE4-Dense8 \
CTX=262656 MEM_FRAC=0.85 CHUNK=8192 MAX_BS=8 LOGF=/tmp/sglang-p2-mixed-256k.log \
exec bash "$WORK/start-sglang-opt.sh"
