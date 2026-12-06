# 2026-12-06 Qwen4-35B-A3B — dense int8（v1）负结果

## 结论

把 QSA `q/k/v/o_proj` 与 GDN `out_proj` 从 BF16 量化到 W8A8 INT8 后：

- **prefill 没有提升**（32K 5,938 vs 5,918–5,959；256K 3,800–3,851 vs 3,786–3,832，均在噪声内）；
- **decode 变慢约 11–12%**（32K 71.5 vs 81.4；256K 70.1–70.4 vs 79.4）。

vLLM 为这些 Linear 选择的是 `TritonInt8ScaledMMLinearKernel`。在 gfx90a 上，
它的 GEMM 速度没有超过 BF16 的 rocBLAS/Tensile（Cijk）kernel，而动态 per-token
激活量化每次调用都有额外开销；decode（M=1）尤其吃亏。

**已回退到 expert-only W8A8 + MoE 调优配置。** dense int8 checkpoint 和 overlay
保留在 NFS 上作为记录，不再提供服务。

## 产物

| 项 | 路径 |
|---|---|
| 量化脚本 | `scripts/quantize_qwen4_dense_w8a8.py` |
| 新 checkpoint | `/mnt/qnap/llm-models/Qwen4-35B-A3B/local-Qwen4-35B-A3B-W8A8-INT8-dense`（56G） |
| vLLM overlay | `/home/magicdian/qwen4-dense-int8-exp` |
| 转换报告 | checkpoint 内 `conversion-report-dense.json` |

## 目标与实现

量化目标（70 个 tensor，约 514M 参数）：

- `self_attn.{q,k,v,o}_proj`（10 个 QSA 层，40 个 tensor）
- `linear_attn.out_proj`（30 个 GDN 层，30 个 tensor）

方案与 experts 一致：per-output-channel 对称 int8 权重（`scale = amax/127`），
动态 per-token int8 激活。未包含：

- `linear_attn.in_proj_qkvz`：2 个 checkpoint tensor → 4 个 shard 的 packed
  合并，scale 路径没有验证，留作 v2；
- `hyper_connection.*`：模型代码显式 `quant_config=None`，无法量化；
- `mlp.shared_expert.*`、router、norms、PLE、lm_head、embed：保持 BF16。

## 加载验证

启动成功，无 missing keys：

```text
Selected TritonInt8ScaledMMLinearKernel for CompressedTensorsW8A8Int8
GPU KV cache size: 1,154,270 tokens   (expert-only: 1,139,620，+14.6K)
```

## 基准（同一 1M profile + MoE 8192 调优）

| 场景 | expert-only W8A8 | dense int8 v1 |
|---|---:|---:|
| 32K prefill | 5,918–5,959 | 5,938 |
| 256K prefill | 3,786–3,832 | 3,800–3,851 |
| 32K decode | 81.4 | **71.5** |
| 256K decode | 79.4 | **70.1–70.4** |

## 为什么不继续 v2

v2 会把最大的 GDN `in_proj_qkvz`（约 755M 参数）也量化，但它仍然走同一个
`TritonInt8ScaledMMLinearKernel`。既然 v1 的单 GEMM 已经不比 BF16 快，且
decode 明确变慢，v2 的期望收益仍是负的。要翻盘需要 gfx90a 上更快的 int8
GEMM（AITER/CK 的 dense int8 在本环境不存在，davetha 的 1.48× 是另一套
kernel），这已超出配置层面。

## 复现

```bash
# 转换（venv python）
~/vllm033/bin/python scripts/quantize_qwen4_dense_w8a8.py \
  --src /mnt/qnap/llm-models/Qwen4-35B-A3B/local-Qwen4-35B-A3B-W8A8-INT8 \
  --dst /mnt/qnap/llm-models/Qwen4-35B-A3B/local-Qwen4-35B-A3B-W8A8-INT8-dense
# 服务：把 --model 换成 /home/magicdian/qwen4-dense-int8-exp
```
