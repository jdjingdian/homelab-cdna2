#!/bin/bash
# usage: FAST=0|1 PROF=0|1 start-qwen4-160w.sh  (RAISE: 1 to launch *not* background)
FAST=${FAST:-0}
PROF=${PROF:-0}
UNION_BUILD=${UNION_BUILD:-1}
GDN_TUNE=${GDN_TUNE:-0}
GDN_AITER_PREP=${GDN_AITER_PREP:-0}
GDN_AITER_AUTOTUNE=${GDN_AITER_AUTOTUNE:-0}
LOGF=${LOGF:-/tmp/qwen4-1m-final.log}
cd /home/magicdian/vllm033 || exit 1
export ROCM_PATH=/opt/rocm HIP_PATH=/opt/rocm \
  LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib64 \
  VLLM_ROCM_USE_AITER=0 VLLM_ENGINE_READY_TIMEOUT_S=1800 \
  VLLM_TUNED_CONFIG_FOLDER=/home/magicdian/moe-tuned \
  VLLM_QSA_UNION=1 VLLM_QSA_INDEXER_GEMM=1 VLLM_QSA_UNION_BUILD=$UNION_BUILD \
  PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0 \
  PYTORCH_TUNABLEOP_FILENAME=/home/magicdian/tunableop_rocm.csv \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  QWEN4_HC_FAST=$FAST \
  VLLM_GDN_TUNE=$GDN_TUNE \
  VLLM_GDN_AITER_PREP=$GDN_AITER_PREP \
  GATED_DELTA_RULE_TRITON_AUTOTUNE=$GDN_AITER_AUTOTUNE
EXTRA=""
if [ "$PROF" = "1" ]; then
  EXTRA="--profiler-config {\"profiler\":\"torch\",\"torch_profiler_dir\":\"/tmp/vllm-prof3\",\"torch_profiler_with_stack\":false}"
fi
echo "FAST=$FAST PROF=$PROF UNION_BUILD=$UNION_BUILD GDN_TUNE=$GDN_TUNE GDN_AITER_PREP=$GDN_AITER_PREP GDN_AITER_AUTOTUNE=$GDN_AITER_AUTOTUNE LOG=$LOGF"
setsid nohup ./bin/vllm serve /home/magicdian/qwen4-w8a8-exp \
  --served-model-name Qwen4-35B-A3B --host 0.0.0.0 --port 8000 \
  --trust-remote-code --language-model-only \
  --max-model-len 1048576 --max-num-seqs 1 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.95 \
  --chat-template /home/magicdian/qwen4-w8a8-exp/tokenizer-compat/chat_template.jinja \
  $EXTRA < /dev/null > "$LOGF" 2>&1 &
echo launched pid $!
