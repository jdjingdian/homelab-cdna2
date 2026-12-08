#!/usr/bin/env bash
set -euo pipefail
source /home/magicdian/sglang-rocm102/bin/activate
unset SGLANG_USE_AITER SGLANG_USE_AITER_UNIFIED_ATTN AITER_FLYDSL_FORCE
export PYTORCH_TUNABLEOP_ENABLED="${PYTORCH_TUNABLEOP_ENABLED:-1}"
export PYTORCH_TUNABLEOP_TUNING="${PYTORCH_TUNABLEOP_TUNING:-0}"
export PYTORCH_TUNABLEOP_FILENAME="${PYTORCH_TUNABLEOP_FILENAME:-/mnt/qnap/llm-resources/mi210-sglang-work/tunableop_rocm102_200w.csv}"
exec bash /mnt/qnap/llm-resources/mi210-sglang-work/start-sglang-gate0.sh
