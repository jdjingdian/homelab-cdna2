# Roadmap

当前主线是 256K 单流推理。下面按优先级列出还没做的验证和优化。

## 优先级

| 优先级 | 项目 | 状态 | 验收标准 / 实际结果 |
|---|---|---|---|
| P0 | QSA 的 max_model_len 依赖 | **已完成** | vLLM 256K 1,218 → 7,015；SGLang 256K **6,956–7,026** |
| P0 | 双 profile 服务 | **已合并消除** | 单一 1M/256K 配置不再有 max-len 退化 |
| P1 | 完整 1M 请求 | **已完成（双针 NIAH 全中）** | SGLang W8A8 `5,299 / 70.0` (`62.76 GiB`)；**Mixed+DFlash2 `5,169 / 94.8` (`60.44 GiB`)** |
| P1 | 多并发（`c=3/5`） | **已完成** | SGLang W8A8 `4K c=5` **`238.3 tok/s`**（`153.5W`）；`256K c=3` 稳态 `143.6 tok/s` |
| P1 | QSA prefill 内核 | **已完成（超额）** | 200W 256K 达 **6,956–7,026**（32K `7,818`；300W 256K `8,770` / 32K `9,866`） |
| P1 | decode 内核优化 | **已完成** | 非投机 200W：W8A8 **105.5** / Mixed INT4-INT8 **119.6 tok/s**；DFlash2 数学 **196–212** / 结构化 **250–318 tok/s** |
| P2 | MTP 投机解码 | **已完成（N=1）** | vLLM 160W MTP N=1 **96.45 tok/s**（+20.4%，1M `util=0.985`）；N=2/3 已判负 |
| P2 | 混合 INT4/INT8 + Dense INT8 | **已完成（逆转负结论）** | `local-Qwen4-35B-A3B-MoE4-Dense8`（20.81 GiB），10/10 + 1M NIAH 全过，4K **119.6** / 256K **103.9 tok/s** |
| P2 | KV Cache 量化评估 | **已结案（NO-GO）** | 坚持原生 BF16 KV，见 [ROI 报告](../results/2026-12-08-qwen4-kv-quant-roi.md) |
| P3 | DFlash2 (`gfx90a`) | **已完成（全量 CUDA Graph）** | SGLang ROCm 10.2 解锁全量 Target/Draft CUDA Graph，且通过 Mixed 量化实现 **1M 原生 BF16 KV + DFlash2 零 OOM 共存** |
| P3 | 上游 `main` 追踪分叉 + 四支柱质量 A/B 评测 | **已完成（2026-12-09）** | [`jdjingdian/sglang@mi210-gfx90a`](https://github.com/jdjingdian/sglang/tree/mi210-gfx90a) + 964 题 A/B：锁定 **`W8A8-INT8 + DFlash2`** 为 256K/Agent/并发主力（OpenCode `8/8`, 双盲 `4:1:3`, `bs=4` `295.6 tok/s`），见 [A/B 报告](../results/2026-12-09-qwen4-w8a8-vs-moe4-quality-ab.md) |
| 后续 P1 | SGLang HiCache（L2 96GB RAM + L3 本地 NVMe / iSER） | 待推进 | 基于 `W8A8-INT8 + DFlash2` 稳定算子基线引入分层前缀缓存，加速多轮长会话复热 |
| 后续 P1 | DFlash Draft KV Ring | 待推进 | 配合 HiCache L2/L3 与超长对话约束草稿显存占用 |
| 后续 P2 | Mixed `M>8` 按激活专家拆包 INT4→INT8 Verify 核 | 待推进 | 解决 `bs=4` DFlash2 (`M=32`) 跌落全 256 专家整层解包导致慢 `2.63×` 的瓶颈 |
| 后续 P2 | 原始 BF16 + 全专家覆盖 AWQ/AutoRound 校准 4-bit | 待推进 | 若需把 `MoE4-Dense8` 救回近无损并消除 `<think>` 冗长循环，须走 BF16 + `calibrate_all_experts` 激活感知校准 |
| 后续 P3 | 多请求 Tiled Indexer | 待推进 | 为并发长上下文 prefill 扩展多请求分块 Indexer GEMM |

## QSA 的 max_model_len 依赖（P0）

2026-12-06 实测：

- 256K prefill：256K-max 档 2,542 / 1M-max 档 **1,218**；
- 32K prefill：离线 32K-max 引擎 ~4,128 / 上线 1M-max **~1,300**（稳态，非 JIT）；
- JIT 只影响首个形状；稳态差异来自 QSA kernel 按 `max_model_len` 而不是实际
  请求长度选择 tile/grid/indexer 预算。

下一步：

1. 读 `vllm/models/qwen4_exp/amd/qsa.py`、`qsa_indexer.py`、`common/qsa.py`；
2. 用 application-mode `rocprofv3` 对比同一 32K prompt 在两种 max-len 下的 QSA kernel；
3. 把预算改为按请求长度（或为短上下文单独选 kernel/tile）；
4. A/B：32K 回到 4K 级、256K 回到 2.5K+，且 1M 不退化。

## 双 profile

- 256K 吞吐档：`--max-model-len 262144 --max-num-batched-tokens 32768
  --gpu-memory-utilization 0.92`（prefill 2,957，KV 705,147）。
- 1M 档：`--max-model-len 1048576 --max-num-batched-tokens 8192
  --gpu-memory-utilization 0.95`（KV 1,138,573）。
- 在 QSA max-len 修复前，这是 256K 性能的立即答案；修复后可以合并。

## W8A8 质量评测

当前只有单 expert 的相对误差（约 1.1%）和 4K 输出连贯性检查，没有系统质量数据。计划：

1. 固定一组 prompt（推理、代码、长文摘要各若干），temperature 0；
2. 同一组 prompt 分别跑 FP8 和 W8A8，比较输出前缀/完整回答；
3. 跑 GSM8K 或 MATH 的小子集，记录准确率；
4. 如果 W8A8 明显下降，再评估 per-group 量化或保留部分 experts 的 FP8。

## 1M

2026-12-06 已启动 1M 档：`--max-model-len 1048576 --gpu-memory-utilization 0.95`，
KV **1,138,573 tokens**（1.09×），完整 1M 容量可用。但 1M max-len 让 256K prefill
从 2,542 掉到 1,218、32K 从 4.1K 掉到 1.3K（见 QSA max_model_len 一节）。

测试计划：

1. 用 `--max-model-len 1048576` 重启，确认 KV 池 ≥ 1,048,576；
2. 用 `scripts/bench_openai_longctx.py` 构造约 1,000,000 token 的 prompt；
3. 记录 TTFT、prefill、decode、HBM、host RAM；
4. 检查 dmesg 是否有 KIQ/HDP/reset；
5. 把结果写入 `results/`。

按 256K 的 2,542 tok/s 估算，1M prefill 约 7 分钟。实际会受 Triton JIT、chunked prefill 和 attention 复杂度影响。

## MTP 3

**2026-12-06 状态：暂缓。** 用户要求先完成确定性算子优化；一次 MTP 3 启动
（`index_share_for_mtp_iteration` + `draft_lm_head_quantization=fp8`）在 engine init 失败。
未来若启用，优先 DFlash2（PPU 数据 361 vs 212），MTP 作为 fallback。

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

2026-12-06 结果：chunk 32768 把 256K prefill 从 2,542 提到 2,957（+12.3%），
但 KV 池从 1,046,543 降到 705,147；JIT 只是首形状噪声，稳态 1M 档的 1.3K/1.2K
是 QSA max-len 路径，不是预热能解决的。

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
