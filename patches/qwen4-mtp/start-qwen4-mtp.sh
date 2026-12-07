#!/bin/bash
# MTP experiment launcher (does not replace production start-qwen4-160w.sh)
# usage: MTP_N=1 ./start-qwen4-mtp.sh
FAST=${FAST:-1}
PROF=${PROF:-0}
UNION_BUILD=${UNION_BUILD:-1}
ACTQUANT=${ACTQUANT:-1}
TRITON_GEMV=${TRITON_GEMV:-0}
MTP_N=${MTP_N:-1}
MAXLEN=${MAXLEN:-1048576}
UTIL=${UTIL:-0.985}
LOGF=${LOGF:-/tmp/qwen4-mtp-n${MTP_N}.log}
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
  VLLM_QWEN4_HC_FAST=$FAST \
  VLLM_QWEN4_FUSED_MOE_ACTQUANT=$ACTQUANT \
  VLLM_QWEN4_TRITON_GEMV=$TRITON_GEMV
SPEC="{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_N}}"
echo "MAXLEN=$MAXLEN UTIL=$UTIL MTP_N=$MTP_N FAST=$FAST UNION_BUILD=$UNION_BUILD ACTQUANT=$ACTQUANT GEMV=$TRITON_GEMV LOG=$LOGF SPEC=$SPEC"
setsid nohup ./bin/vllm serve /home/magicdian/qwen4-w8a8-exp \
  --served-model-name Qwen4-35B-A3B --host 0.0.0.0 --port 8000 \
  --trust-remote-code --language-model-only \
  --max-model-len $MAXLEN --max-num-seqs 1 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization $UTIL \
  --chat-template /home/magicdian/qwen4-w8a8-exp/tokenizer-compat/chat_template.jinja \
  --speculative-config "$SPEC" \
  < /dev/null > "$LOGF" 2>&1 &
echo launched pid $!
