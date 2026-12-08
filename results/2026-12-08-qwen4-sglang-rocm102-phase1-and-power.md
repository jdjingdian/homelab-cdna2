# 2026-12-08：SGLang ROCm 10.2 Phase 1（6 轮算子优化 + 1M 原生 BF16 KV + 160–300W 散热留档）

## 测试环境

| 项 | 值 |
|---|---|
| GPU | AMD Instinct MI210 ×1（`gfx90a` / CDNA2，64 GiB HBM2e，1,638 GB/s） |
| 主机 | `vm_homelab_gpu_rocm`（EPYC 7402P，24 vCPU，62 GiB 可用 RAM，Ubuntu 24.04） |
| 运行时 | 独立 venv `/home/magicdian/sglang-rocm102`：ROCm 10.2.0 / PyTorch 2.14.0 / Triton 3.9.0 / `sglang-kernel 0.4.11` / `rocprofv3 1.4.2` |
| SGLang 基线与分支 | 基于 [PR #55182](https://github.com/sgl-project/sglang/pull/55182)（`87c7111d`），分支 `mi210-gfx90a-qwen4`（6 轮提交 `ef0e1fa7..a5810f73`，补丁见 `patches/sglang-rocm102/0001..0008`） |
| 模型变体 | `local-Qwen4-35B-A3B-W8A8-INT8`（routed experts INT8，PLE FP8 pinned-host，其余 BF16） |
| 服务参数 | `--tp-size 1 --attention-backend triton --linear-attn-backend triton --chunked-prefill-size 8192 --disable-radix-cache --ple-offload-embedding --ple-offload-backend pinned`（全程禁用 AITER/FlyDSL） |

---

## 1. Phase 1 逐轮优化成果（200W 主口径，`262,144` tok 单流非投机，全部 10/10 正确性通过）

| 轮次 | Patch / Commit | 核心改动 | 256K Prefill (tok/s) | 256K Decode (tok/s) | ITL (ms) | Peak VRAM (GiB) |
|---|---|---|---:|---:|---:|---:|
| Base | `0001`–`0002` (`2e7d44d0`) | `gfx90a` 启动基线（无 TileLang，Indexer 退化 FP32 `einsum`） | 4,637.1 | 35.03 | 28.55 | 59.61 |
| R1 | `0003` (`ef0e1fa7`) | 纯 Triton BF16 MFMA QSA Indexer MQA（`10.6×` prefill / `4.3–15.3×` decode） | 5,680.6 (+22.5%) | 37.58 (+7.3%) | 26.61 | 59.61 |
| R2 | `0004` (`916d732e`) | `fused_moe_kernel` `tl.int32` AGPR 累加 + MI210 `triton_3_9_0` 双 `up`/`down` JSON | 6,426.8 (+38.6%) | 38.57 (+10.1%) | 25.93 | 59.61 |
| R3 | `0005` (`e96828c4`) | PR `#55190` 原地 Split-K QSA decode（`13.7×`）+ 预解析分页 `R=2` Tile-Union prefill（消除 `pack_kv`） | 6,676.9 (+44.0%) | 41.59 (+18.7%) | 24.04 | **57.55** (−2.06) |
| R4 | `0006` (`3eb2745d`) | 替换 3 道 `acq_rel` 自旋屏障 HC mix 为无屏障 HIP 双核（`4.50×`）+ PR `#55191` | 6,789.3 (+46.4%) | 51.40 (+46.7%) | 19.46 | 57.55 |
| R5 | `0007` (`15739a95`) | 位精确 `int32` 联合 K+V Triton FP4 伪量化（`55.8×`）+ PR `#55858` PLE gate + PR `#55192` 1-D M-RoPE | 6,832.1 (+47.3%) | 56.44 (+61.1%) | 17.72 | 57.54 |
| **R6** | `0008` (`a5810f73`) | ROCm 10.2 `PYTORCH_TUNABLEOP` CSV（140 形状）+ Triton `M=1` Skinny BF16 GEMV + 融合 `shared_expert_gate`（`27.8×`） | **6,911.1** *(R1 `7,025.5`)* | **76.88** *(R1 `80.98`)* | **13.01** *(12.35)* | **57.66** |

- **32K（200W）**：Prefill **`7,817.6 tok/s`**（反超 vLLM 25 轮 `7,489` +4.4%），Decode **`85.84 tok/s`**（反超 vLLM `84.0` +2.2%）。
- **160W 256K**：Prefill `5,741.9 tok/s`（`36.61 tok/J`），Decode **`80.73 tok/s`**（`0.515 tok/J`，纯 decode 不受 160W 功耗墙限制）。
- **1M 原生 BF16 KV（`CTX=1048576, MEM_FRAC=0.93`, 200W）**：原生分配 **`1,122,752` tokens BF16 KV**；`1,018,062` prompt + `128` output 完整实测 **520K & 965K 双针 NIAH 全命中**，1M Prefill **`5,299.2 tok/s`**（TTFT `192.12s`），1M Decode **`70.02 tok/s`**（ITL `14.28 ms`），Peak VRAM **`62.76 GiB`**。
- **并发扩展（4K `max=256`, 200W）**：`c=1` `86.94` → `c=3` `147.76`（1.70×）→ `c=5` **`223.08 tok/s`**（2.57×，稳态 5 流并行窗 `250.95 tok/s = 2.89×`，`153.2W`）；`256K c=3` 稳态窗 `143.6 tok/s`（零 OOM）。

---

## 2. 全功耗档位性能与散热留档（`160W / 200W / 250W / 300W`，满速风扇实测）

在 R6 终态（`a5810f73`）下将机箱风扇调至最大，实测 160W–300W 全档位性能与 1 Hz 传感器温升（保护阈值 `junction ≥ 100°C` 或 `HBM memory ≥ 92°C` 自动中止并恢复 200W）：

| 功耗上限 | 32K Prefill | 32K Decode | 256K Prefill | 256K TTFT | Prefill SCLK | Prefill 能效 | 256K Decode | 4K `c=5` | 峰值 Edge / Junc / **HBM** (°C) | 散热评估 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **160 W** | 6,518.1 | 85.76 | 5,741.9 | 45.66s | 855–893 MHz | **36.61 tok/J** | **80.73** | 207.48 | — / ≤76 / 宽松 | 静音长稳，Decode 零损失 |
| **200 W（推荐）** | 7,817.6 | 85.84 | 6,911.1 *(R1 `7,025.5`)* | 37.31–37.93s | 1110–1140 MHz | 34.96–36.62 | 76.88–80.98 | **223.08** | — / **81** / 充裕 | **最佳长期甜蜜点** |
| **250 W** | 9,130.6 | **86.09** | **8,116.2** *(R1 `8,187.4`)* | 32.02–32.58s | 1370–1385 MHz | 33.85 | 79.00 *(R1 `81.33`)* | 220.13 | 73 / 83 / **87** | 满扇短时可用，连续 1M 偏紧 |
| **300 W（满 TDP）** | **9,866.0** | 85.96 | **8,770.2** *(R1)* | **29.89s** | **1590–1680 MHz** | 31.58 | 76.33 | *(中止)* | 77 / 90 / **92 ⚠️** | **HBM 散热不足**：满扇仅 40–45s 触及 `92°C` 保护线 |

### 关键结论
1. **散热瓶颈在 HBM2e 而非 GPU Core**：300W 下核心结温仅 `90°C`（距 105°C 尚余 15°C），但 HBM2e 40 秒即触 `92°C`；**200W** 是兼顾风噪、HBM 寿命与能效的最佳长期档位。
2. **Decode 在 ≥200W 零增益**：32K/256K decode 与 `4K c=5` 在 200W/250W/300W 完全持平；256K Prefill 在 300W 满频（1,680 MHz）亦封顶于 `~8,770 tok/s`。
