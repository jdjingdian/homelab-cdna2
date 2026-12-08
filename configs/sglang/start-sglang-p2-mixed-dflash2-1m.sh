#!/usr/bin/env bash
set -euo pipefail
WORK=/mnt/qnap/llm-resources/mi210-sglang-work
export SGLANG_ROCM_MUSE_DFLASH_FUSED_CONV=1
MODEL=/mnt/qnap/llm-models/Qwen4-35B-A3B/local-Qwen4-35B-A3B-MoE4-Dense8 \
CTX=1048576 MEM_FRAC=0.88 CHUNK=8192 MAX_BS=2 LOGF=/tmp/sglang-p2-mixed-dflash2-1m.log \
EXTRA_ARGS="--speculative-algorithm DFLASH --speculative-draft-model-path /mnt/qnap/llm-models/Qwen4-35B-A3B/RadixArk-Qwen4-35B-A3B-DFlash2-draft --speculative-dflash-block-size 8 --speculative-draft-kv-cache-dtype bf16 --speculative-use-block-verification" \
exec bash "$WORK/start-sglang-opt.sh"
