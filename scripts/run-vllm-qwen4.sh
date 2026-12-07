#!/usr/bin/env bash
set -euo pipefail

: "${VLLM_BIN:?set VLLM_BIN to the vLLM executable}"
: "${MODEL_DIR:?set MODEL_DIR to the vLLM overlay directory}"
: "${CHAT_TEMPLATE:?set CHAT_TEMPLATE to tokenizer-compat/chat_template.jinja}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
SERVED_NAME="${SERVED_NAME:-Qwen4-35B-A3B}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.92}"

export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
export HIP_PATH="${HIP_PATH:-/opt/rocm}"
export VLLM_ROCM_USE_AITER="${VLLM_ROCM_USE_AITER:-0}"
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-1800}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
# Optimized Qwen4 deployment (2026-12-07): MoE tuned JSON, QSA indexer GEMM,
# tile-union, and the TunableOp CSV. Copy the repo CSV to
# "$HOME/tunableop_rocm0.csv" first; a version mismatch falls back to baseline.
export VLLM_TUNED_CONFIG_FOLDER="${VLLM_TUNED_CONFIG_FOLDER:-$HOME/moe-tuned}"
export VLLM_QSA_INDEXER_GEMM="${VLLM_QSA_INDEXER_GEMM:-1}"
export VLLM_QSA_UNION="${VLLM_QSA_UNION:-1}"
export VLLM_QSA_UNION_BUILD="${VLLM_QSA_UNION_BUILD:-1}"
export PYTORCH_TUNABLEOP_ENABLED="${PYTORCH_TUNABLEOP_ENABLED:-1}"
export PYTORCH_TUNABLEOP_TUNING="${PYTORCH_TUNABLEOP_TUNING:-0}"
export PYTORCH_TUNABLEOP_FILENAME="${PYTORCH_TUNABLEOP_FILENAME:-$HOME/tunableop_rocm0.csv}"

if [[ -z "${LD_LIBRARY_PATH:-}" ]]; then
  export LD_LIBRARY_PATH="${HOME}/vllm033/lib:/opt/rocm/lib:/opt/rocm/lib64"
fi

exec "${VLLM_BIN}" serve "${MODEL_DIR}" \
  --served-model-name "${SERVED_NAME}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --trust-remote-code \
  --language-model-only \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --chat-template "${CHAT_TEMPLATE}"
