# 脚本

| 脚本 | 作用 |
|---|---|
| `check-gpu.sh` | 检查 `gfx90a`、`rocm-smi` 和 dmesg 的 reset/AER/KIQ/HDP；KFD userptr 警告只提示 |
| `prepare-qwen4-overlay.sh` | 生成 vLLM overlay：config 改名到 Qwen4Exp、补 tokenizer `vocab_file`、其余文件 symlink |
| `run-vllm-qwen4.sh` | 用环境变量启动 `vllm serve`；systemd 和 `configs/vllm-qwen4-256k.sh` 都调用它 |
| `convert_qwen4_fp8_to_w8a8.py` | 官方 FP8 → W8A8 experts；PLE 保持 FP8 |
| `bench_openai_longctx.py` | 长上下文 prefill/decode 基准；支持 nonce 避开前缀缓存 |
| `moe-tuned-E256-N512-MI210.json` | MI210 MoE 配置副本 + 8192-token entry（`VLLM_TUNED_CONFIG_FOLDER` 用） |
| `bench_moe_int8_sweep.py` | 合成 int8 MoE 微基准；扫 BLOCK_M/N/K、warps、stages（需停服务） |
| `bench_moe_int8_m7392_sweep.py` / `_explore2.py` | M=7392/676 的 MoE 专用扫描（真实 chunk 尺寸） |
| `bench_moe_int8_ab.py` | MoE 新旧配置同场 A/B（连续负载、温度对齐） |
| `check_moe_config_bitexact.py` | 新旧 MoE 配置在同一组输入上的逐位对比 |
| `summarize_moe_trace.py` | 从 trace 汇总 MoE kernel 时间 |
| `bench_moe_int8_real_routing.py` | 用真实 topk_ids 路由扫描 MoE tile（均匀路由会反转结论） |
| `bench_qsa_topk_real.py` / `bench_qsa_topk_pipeline_ab.py` | indexer top-k 的带宽微基准与 pipeline A/B |
| `check_qsa_topk2.py` | 两阶段 top-k 原型正确性（集合对比） |
| `prof_qsa_indexer_one_layer.py` | 单层 indexer scorer/top-k profile |
| `bench_qsa_union_lowoverlap.py` | union vs per-row 在不同重叠度下的交叉点扫描 |
| `bench_qsa_lowoverlap_perrow_tune.py` | per-row split-K 配置扫描（低重叠对照） |
| `bench_moe_int8_persistent_splitk.py` | MoE persistent / split-K 原型（均判负） |
| `bench_moe_int8_real_routing_200w_sweep.py` | 200W 真实路由 MoE tile 扫描 |
| `prof_moe_real_routing_200w.py` | 200W MoE profiler / padding / wave 分析 |
| `bench_moe_int8_tail_shapes.py` | MoE tail shape（M=676 等）扫描 |
| `bench_moe_int8_bm16_bm32_200w.py` | 200W 真实路由 BM16/BM32 扫描（M=7392/676） |
| `bench_qsa_sparse_triton.py` | QSA sparse attention 微基准；扫 BM/BN/warps/stages（需停服务） |
| `bench_qsa_tile_union.py` | QSA tile-union 原型；对比 per-row kernel，验证正确性并测加速 |
| `bench_qsa_tile_union_real.py` | 用 /tmp/qsa_l3.pt 的真实 top-k 索引测 token 级 union |
| `bench_qsa_tile_union_blocks.py` | block 级无 host-sync union 构建 + 动态循环 kernel；真实索引 |
| `bench_qsa_indexer_gemm.py` | QSA indexer 分块 GEMM 微基准；对比原 kernel 的正确性、top-k 一致性和加速 |
| `analyze_torch_trace.py` | 聚合 PyTorch/Kineto chrome trace 的 GPU kernel 时间（按组/按 kernel） |
| `quality_ab.py` | 固定 prompt + greedy 的端到端输出采集（质量 A/B） |
| `quality_logprob.py` | 取首 token 的 top-2 logprobs，判断是否 near-tie |
| `compare_indexer_dump.py` | 用真实 indexer dump 对比原 kernel 与分块 GEMM 的 logits/top-k |
| `compare_quality.py` | 对比优化/基线两套 greedy 输出 |
| `check_indexer_pack_bitexact.py` | 真实 dump 上对比 packed scorer 与 paged scorer 的 bit-exact |
| `bench_indexer_pack.py` | pack + packed scorer 微基准（真实页表） |
| `bench_qsa_union_longctx.py` | union 长上下文扫描（分散 block id，避免合并访问假象） |
| `diag_real_tail.py` / `diag_union_synth.py` | union/tail 数值诊断 |
| `quantize_qwen4_dense_w8a8.py` | QSA qkv/o + GDN out_proj 的 dense int8 变体（已验证为负结果，保留作记录） |

## 运行顺序

```bash
# 1. GPU 检查
scripts/check-gpu.sh

# 2. 准备 overlay（SRC 可以是官方 FP8 或 W8A8 目录）
scripts/prepare-qwen4-overlay.sh \
  /path/to/models/Qwen4-35B-A3B/local-Qwen4-35B-A3B-W8A8-INT8 \
  "$HOME/qwen4-w8a8-exp"

# 3. 启动
export VLLM_BIN=$HOME/vllm033/bin/vllm
export MODEL_DIR=$HOME/qwen4-w8a8-exp
export CHAT_TEMPLATE=$MODEL_DIR/tokenizer-compat/chat_template.jinja
configs/vllm-qwen4-256k.sh

# 4. 基准（另开终端；使用 vLLM venv，带相同 LD_LIBRARY_PATH）
export LD_LIBRARY_PATH=$HOME/rocm10-core:$HOME/vllm033/lib:/opt/rocm/lib:/opt/rocm/lib64
$HOME/vllm033/bin/python scripts/bench_openai_longctx.py \
  --tokenizer "$HOME/qwen4-w8a8-exp" \
  --prompt-tokens 260000 --max-tokens 16 \
  --nonce "$(date +%s)"
```

`bench_openai_longctx.py` 需要 `transformers` 和 `torch`，所以要用 vLLM venv 运行；如果系统已安装匹配的 `rocprofiler-sdk`，可以去掉 `rocm10-core` 前缀。

## 转换脚本

```bash
$HOME/vllm033/bin/python scripts/convert_qwen4_fp8_to_w8a8.py \
  --src /path/to/Qwen-Qwen4-35B-A3B-FP8 \
  --dst /path/to/local-Qwen4-35B-A3B-W8A8-INT8
```

脚本逐 shard 处理，不会把整个模型读进内存。输出目录需要约 56.2GiB 空间。转换完的 `config.json` 已经包含 compressed-tensors 配置和 `ple_embedding_dtype`，可以直接交给 `prepare-qwen4-overlay.sh`。
| `bench_qsa_indexer_scorer_sweep_200w.py` | 200W indexer scorer tile 扫描（真实 dump，逐位校验） |
| `bench_qsa_indexer_headstack_200w.py` | head-stack scorer 扫描/正确性（200W，bit-exact） |
| `bench_qwen4_fused_silu_quant.py` / `verify_qwen4_fused_silu_quant.py` | MoE SiLU+per-token quant 融合微基准/逐位校验 |
| `ab17_bench.py` | elementwise 融合 A/B 驱动 |
| `verify_qwen4_hc_gate_ulp.py` / `inspect_qwen4_hc_gate_diff.py` | hc gate 的 ulp 校验 / 差异检查 |
| `bench_moe_sum_triton.py` / `bench_se_act.py` | bit-exact Triton moe_sum / shared-expert SwiGLU 微基准 |
| `bench_actquant_iso.py` / `bench_actquant_tune.py` | SiLU+quant 隔离/调优 |
| `bench_qwen4_decode.py` | 2K/128 greedy decode A/B（tok/s） |
| `verify_triton_gemv_exact_ulp.py` | decode GEMV 的 500-seed 整数 ULP 校验 |
| `bench_qwen4_mtp_lossless.py` / `accept_probe.py` | MTP vs 非投机无损对比 / accept rate 探测 |
| `bench_moe_int8_m2.py` / `bench_qsa_sparse_m2.py` | MTP verify M=2 的 MoE/QSA 微基准 |
