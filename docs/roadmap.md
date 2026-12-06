# Roadmap

当前主线是 256K 单流推理。下面按优先级列出还没做的验证和优化。

## 优先级

| 优先级 | 项目 | 状态 | 验收标准 |
|---|---|---|---|
| P0 | 完整 1M 请求 | 未开始 | 一个约 1M token 的 prompt 完成 prefill + 短 decode，不 OOM，记录 TTFT/decode |
| P1 | MTP 3 draft | 未开始 | 4K/32K/256K 的 accept/AL 和 decode 对比无 MTP |
| P1 | 256K 多并发 | 未开始 | C=2/4 的 aggregate 吞吐、TTFT、HBM；mamba state 不溢出 |
| P2 | prefill 调优 | 未开始 | `--max-num-batched-tokens` 和 JIT 预热对 256K prefill 的影响 |
| P2 | W8A8 质量评测 | 未开始 | FP8/W8A8 在同一组 prompt 上的输出对比；GSM8K 小子集准确率；记录差异 |
| P2 | AITER gfx90a dense int8 | 未开始 | attention/GDN 的 dense 投影走 int8，A/B 有收益 |
| P3 | DFlash2 | 评估中 | 明确是否值得为 Qwen4 加 target-tap 和 SGLang 集成 |

## W8A8 质量评测

当前只有单 expert 的相对误差（约 1.1%）和 4K 输出连贯性检查，没有系统质量数据。计划：

1. 固定一组 prompt（推理、代码、长文摘要各若干），temperature 0；
2. 同一组 prompt 分别跑 FP8 和 W8A8，比较输出前缀/完整回答；
3. 跑 GSM8K 或 MATH 的小子集，记录准确率；
4. 如果 W8A8 明显下降，再评估 per-group 量化或保留部分 experts 的 FP8。

## 1M

当前 KV 池在 0.92 利用率下是 1,046,543 token，比完整 1,048,576 少 2,033 个。需要：

```bash
--max-model-len 1048576
--gpu-memory-utilization 0.95
# 或
--kv-cache-memory 27737933824
```

测试计划：

1. 用 `--max-model-len 1048576` 重启，确认 KV 池 ≥ 1,048,576；
2. 用 `scripts/bench_openai_longctx.py` 构造约 1,000,000 token 的 prompt；
3. 记录 TTFT、prefill、decode、HBM、host RAM；
4. 检查 dmesg 是否有 KIQ/HDP/reset；
5. 把结果写入 `results/`。

按 256K 的 2,542 tok/s 估算，1M prefill 约 7 分钟。实际会受 Triton JIT、chunked prefill 和 attention 复杂度影响。

## MTP 3

vLLM 0.33 已注册 `Qwen4ExpMTP`，speculative 配置支持 `qwen4_exp_mtp`。W8A8 产物里的 MTP experts 已经转成 int8。

启动参数：

```bash
--speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```

测量：

- accept length / AL；
- 4K、32K、256K 的 decode 对比；
- MTP 关闭、N=1、N=3 的 A/B；
- 如果 draft 开销导致回退，先试 N=1 或 N=2。

MTP 只影响 decode，不改变 prefill。Qwen4 是稀疏 MoE，MTP 每一步会增加 expert 流量；davetha 在 Qwen3.8 上的 MTP 实验显示 accept 波动很大，不能假设 N=3 一定最快。

## DFlash2

现状：

- vLLM 0.33 有通用的 `DFlash2DraftModel` registry 和 dflash2 speculator；
- `vllm/models/qwen4_exp` 没有 dflash/target-tap 实现，Qwen4 目标模型的 19/23/27/31/35 层 hidden states 没有暴露；
- `RadixArk/Qwen4-35B-A3B-Dflash2` 是 SGLang 格式，官方验证目标是 `RadixArk/Qwen4-35B-A3B-NVFP4` + GB300；不是 W8A8/gfx90a。

如果继续走 DFlash，需要：

1. 给 Qwen4 模型加 target hidden-state 输出（taps）；
2. 移植 hyl64/SGLang 的 DFlash speculator 或对齐 vLLM 的 dflash2 接口；
3. 在 W8A8 目标模型上测 accept；
4. 评估 draft 的 BF16 权重和 KV 对显存的影响。

在这些完成之前，MTP 是更低风险的路径。

## 256K 多并发

当前 `--max-num-seqs 1` 是为了长上下文的 mamba state。KV 池支持 3.99× 256K，但每个序列还有 GDN/mamba state。

测试计划：

1. `--max-num-seqs 4` 重启，确认启动不 OOM；
2. C=2、C=4 发 256K 请求，记录 aggregate decode、TTFT、HBM；
3. 如果 mamba state 不够，降低单请求上下文或减少并发；
4. 把单流和多流结果分开记录。

## prefill 调优

256K prefill 的冷启动有两条 Triton JIT。可以：

- 在启动 warmup 里覆盖 QSA 和 fused MoE 的 256K 形状；
- 调整 `--max-num-batched-tokens`（chunked prefill 的 chunk 大小）；
- 比较 `--enable-chunked-prefill` 开/关的 TTFT 和峰值显存。

## AITER dense int8

davetha 的 gfx90a 工作里，AITER CK int8 密集 GEMM 有约 1.48× decode 收益；CK 2-stage int8 MoE 在 gfx90a 不存在，MoE 仍走 Triton。要移植到 0.33：

1. 找到 0.33 的 AITER gate（`vllm/_aiter_ops.py`、quantization 选择）；
2. 只对 dense linear 放开 gfx90a；
3. A/B 测 attention/GDN 的投影；
4. 不改 MoE 路径。

这是纯优化项，风险高于 MTP。

## 运行时升级

现在用 0.33 rocm72 nightly + config 改名 + ROCm 10 core libs shim。后续可以：

- 等官方 `vllm/vllm-openai-rocm:qwen4` 镜像可下载，或 `vllm/vllm-openai-rocm` 的 5.47GB 层可达；
- 用 vLLM main 的 `Qwen4MoeForConditionalGeneration` 映射和 transformers 5.26-dev，去掉 config 改名；
- 安装匹配 ROCm 7.2.4 的 `rocprofiler-sdk`，去掉跨版本 core libs。

这些升级不改变模型和量化，只是让运行时更接近上游。
