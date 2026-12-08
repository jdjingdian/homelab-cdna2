# 2026-12-08：MI210 (`gfx90a`) 上 Qwen4 QSA KV Cache 量化收益定量 ROI 评估

## 结论（TL;DR）

在单卡 AMD Instinct MI210（`gfx90a`, 63.98 GiB HBM2e）上运行 Qwen4-35B-A3B，**坚持原生 BF16 KV Cache 是唯一最优选择；FP8 KV 与 INT8 KV 均明确 NO-GO**。

| KV 方案 | 单 token 成本 | 1M 体积 | Decode 读取（固定 top-2048） | 速度影响（`gfx90a`） | 显存容量影响 | 裁决 |
|---|---:|---:|---:|---|---|---|
| **原生 BF16 KV** | `20.625 KiB` | `20.63 GiB` | **`40.0 MiB/step`**（`<0.4%` 步长） | **最优基线** | 配合 `local-Qwen4-35B-A3B-MoE4-Dense8`（20.81 GiB 权重），原生分配 **`1.67M`**（非投机）或 **`1.19M` + DFlash2**（零 OOM） | **推荐** |
| **FP8 KV** | `10.625 KiB` | `10.63 GiB` | `20.0 MiB/step` | **灾难性回退**：无原生 FP8 ALU，本机实测 256K Prefill 暴跌 **`-2.9×`**（`1,032 tok/s`） | 虽省 10 GiB 但速度不可用 | **NO-GO** |
| **INT8 KV** | `~10.9 KiB` | `~10.9 GiB` | `~21.0 MiB/step` | **零收益/负收益**：理论带宽最多省 `0.018 ms/step`（`<0.2%`），稀疏分页反量化实测反慢 `4–5×`（[sglang#37798](https://github.com/sgl-project/sglang/pull/37798)） | 权重混合量化已省 **`15.73 GiB`**（远超 KV 量化节省的 ~9.7 GiB），容量瓶颈已消除 | **NO-GO** |

## 带宽与显存依据

1. **QSA 天然极小 KV**：全模型 40 层中 30 层为 GDN 线性注意力（固定 state，8 并发仅 `0.54 GiB`），仅 10 层 QSA × 2 KV heads × 256 dim = `20.00 KiB/tok` + 压缩 Indexer K `0.625 KiB/tok` = **`20.625 KiB/tok`**（传统 40 层 8-KV-head 模型的 1/16）。
2. **稀疏 Top-2048 使 KV 读取近乎免费**：无论 32K、256K 还是 1M，Decode 每步固定只读 `10 × 2048 × 2 × 256 × 2 × 2 B = 40.0 MiB`（`~0.036 ms/step`），在总步长（`8.36–9.62 ms`）中占比 `<0.4%`。256K Decode 相对 4K 变慢的根因是 QSA Indexer 对 65,536 块的打分排序，而非 KV 读取带宽。
3. **权重混合量化在四个维度全面碾压 KV 量化**：`local-Qwen4-35B-A3B-MoE4-Dense8` 释放 **`15.73 GiB`** 权重显存（`36.54 → 20.81 GiB`），同时带来非投机 Decode `+13%~+38%` 加速、10/10 + 1M 双针 NIAH 零失真、以及单卡 64 GiB **1M 原生 BF16 KV + DFlash2 零 OOM 共存**（实测峰值 `60.44 GiB`）。

## 外部参考

- SGLang PR `#37798`（QSA 量化 KV 稀疏分页实测）：https://github.com/sgl-project/sglang/pull/37798
- vLLM PR `#41954`（INT8 vs FP8 KV Cache 对比）：https://github.com/vllm-project/vllm/pull/41954
- SGLang PR `#55622`（CUDA SM<89 FP8 QSA KV）：https://github.com/sgl-project/sglang/pull/55622
