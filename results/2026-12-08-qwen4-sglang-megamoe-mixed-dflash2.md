# 2026-12-08：SGLang ROCm 10.2 Phase 2（Mega MoE + 混合 INT4/INT8 + `gfx90a` DFlash2 + 1M 原生 BF16 KV 共存）

## 测试环境

| 项 | 值 |
|---|---|
| GPU / 功耗 | AMD Instinct MI210 ×1（`gfx90a`, 64 GiB HBM2e），**200.0 W** |
| 运行时与分支 | SGLang ROCm 10.2.0 / PyTorch 2.14.0 / Triton 3.9.0，分支 `mi210-gfx90a-qwen4-p2`（补丁 `patches/sglang-rocm102/0009..0012`，基于 Phase 1 `a5810f73`） |
| 禁用组件 | AITER / FlyDSL 全程禁用 |
| 模型变体 | ① `local-Qwen4-35B-A3B-W8A8-INT8`（36.54 GiB GPU 权重）；② **`local-Qwen4-35B-A3B-MoE4-Dense8`**（**20.81 GiB** GPU 权重，省 `15.73 GiB`）；③ Draft **`RadixArk-Qwen4-35B-A3B-DFlash2-draft`**（753.7 MiB BF16，`block_size=8`） |

---

## 1. 四轮递进优化摘要（`patches/sglang-rocm102/0009..0012`）

1. **P2-R1（`0009`, `e2a7fa00`）**：HIP 融合 GDN `in_proj_qkvz + in_proj_ba`（`12352×2048`，省 30 次 launch）；升级 `_hip_skinny_gemv_m1_bf16` 至单归约 `N<=16384`（`1,082–1,390 GB/s`）；启用 100% bit-exact 纯 Triton `moe_fused_gate` 路由（`14.8→4.0 us`）与 split-D 小 `M` `silu_and_mul`（`5.6→1.7 us`）。
2. **P2-R2（`0010`, `b8f842b6`）— 单卡零排序融合 Mega MoE INT8（`M <= 6`）**：彻底消除 `moe_align_block_size`、`count_and_sort`、`per_token_quant_int8`、`act_and_mul`、`moe_sum`（每步省 240 次发射）；独立微基准 `M=1` **`53.1 → 25.4 us (2.09×)`**（`cos=1.000000`）。
3. **P2-R3（`0011`, `7921dc78`）— 混合量化 `Routed-INT4-G128 + Dense-INT8` 与 CDNA2 专属核**：
   - 生成 [`local-Qwen4-35B-A3B-MoE4-Dense8`](../models/manifests/local-Qwen4-35B-A3B-MoE4-Dense8.model-source.md)（31,488 路由专家 INT4-G128 MSE 裁剪 `avg_cos=0.993838`；250 稠密投影 INT8 逐通道 `avg_cos=0.999833`；`lm_head`/FP8 PLE 等保持原精度），GPU 加载显存从 `36.54` 骤降至 **`20.81 GiB`**（`mem_frac=0.85` 即分配 **`1,668,608` tokens** 原生 BF16 KV）。
   - **原生 HIP 无借位 SWAR `sdot4` Mega MoE INT4 (`M <= 8`)**：通过无跨字节借位公式 `(((x & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u` 喂入 `__builtin_amdgcn_sdot4`，`M=1` 达 **`23.2 us`**（`cos=0.999886`）。
   - **片上 `uint4` INT4→INT8 拆包 + 181-TOPS INT8 MFMA Prefill (`M > 8`)**：克服 CDNA2 无 INT4 MFMA 导致的 W4A16 prefill 崩塌，单层从 `19.13 ms` 降至 **`7.67 ms`（`2.49×` 提速，`cos=0.999981`）**。
   - **三段式 Dense INT8 路由（彻底逆转 `2026-12-06-qwen4-dense-int8-negative.md` 的 `-12%` 负结论！）**：`M=1`/L2 权重走 W8A16 GEMV（`1,169 GB/s`），`2<=M<=16` 且 `N>=4096` 走单读 BF16-dot（`GDN_in M=5/8` 提速 `2.69×/3.79×`），`M>16` 走融合 `tl.int32` AGPR INT8 MFMA（比 BF16 `F.linear` 快 `+5–12%`）。
   - 修复 SGLang `compressed_tensors` 混合精度 `scheme_format` 校检缺陷。
4. **P2-R4（`0012`, `87387ccb`）— 解锁 `gfx90a` DFlash2（`block_size=8`）全量 CUDA Graph**：
   - 仅 4 文件 16 行净改动解除 `triton_backend.py`、`verify_sampling.py`、`dflash_worker_v2.py`、`models/dflash.py` 中的 `gfx950/CUDA` 独占门控，解锁纯 Triton `tree_speculative_sampling_target_only_triton` 与 `conv_prepare + conv_finish_add_rmsnorm` 融合；
   - 实测 Target Verify 与 Draft Verify 均为 **100% `backend=full` CUDA Graph**（Selector 折叠入图），零静默降级、无 `basalt#1850` >2.2K 接受率坍塌。

---

## 2. 全配置 200W 实测汇总表

| 配置（200W, 原生 BF16 KV） | 权重显存 | 4K Decode | 32K Decode | 256K Prefill / Decode | 1M Prefill / Decode | 4K `c=5` 聚合 | 正确性 |
|---|---:|---:|---:|---:|---:|---:|:---:|
| Phase 1 R6（W8A8 非投机） | 36.54 GiB | 86.94 | 85.84 | `6,911.1` / `76.88` (R1 `80.98`) | `5,299.2` / `70.02` (`62.76 GiB`) | 223.08 | 10/10 |
| **轨道 A：无损 W8A8 + Mega MoE INT8**（非投机） | 36.54 GiB | **`105.48`** (`9.48ms`) | **`104.50`** (`9.57ms`) | **`6,955.6`** / **`91.65`** (R1 **`96.50`**) | 支持（~1.12M KV） | **`238.34`** (`153.5W`) | **10/10** |
| **轨道 B：Mixed INT4/INT8**（非投机） | **`20.81 GiB`** | **`119.59`** (`8.36ms`) | **`118.15`** (`8.46ms`) | `6,505.4` / **`103.93`** (R1 **`106.59`**) | 原生 **`1.67M`** KV (@0.85) | `202.71` (`179.1W`) | **10/10** |
| **轨道 C-1：无损 W8A8 + DFlash2 (`256K`)** | `36.74+1.25 GiB` | **`281.88`** (R1 **`318.04`**)\* | — | **`6,991.1`** / **`267.49`**\* (`57.91 GiB`) | OOM（硬超 ~5.4 GiB） | — | PASS |
| **轨道 C-2：Mixed INT4/INT8 + DFlash2 (`256K/1M`)** | **`20.81+1.25 GiB`** | **`217.92`** (R1 `223.5`)\* | **`276.38`**\* (`3.62ms`) | `6,564.0` / **`250.13`**\* (`55.32 GiB`) | **`5,168.5` / `94.80`** (**PASS**, **`60.44 GiB`**) | — | **10/10 + 1M NIAH** |

> \*`bench_harness` 为合成长上下文（`AL = 5.4–7.95`）；真实无重复提示词表现见 §3。

---

## 3. DFlash2 真实无重复多领域诚实评测（200W, `temperature=0`, `max_tokens=256`）

| 提示词领域 | Mixed 非投机 | Mixed + DFlash2 | W8A8 + DFlash2 | 备注 |
|---|---:|---:|---:|---|
| 数学分步推导（数论/级数/概率） | `86.14 tok/s` | **`195.95 tok/s`**（decode **`203.63`**, `AL 6.35`） | **`212.42 tok/s`**（`AL 5.05`） | 高结构推理收益最大 |
| Python 工程代码（LRU+TTL+RLock+单测） | `70.29 tok/s` | **`136.47 tok/s`**（decode `135–149`, `AL 4.33`） | **`110.87 tok/s`**（decode `154.67`, `AL 4.47`） | 稳定正加速 |
| 通用英文技术散文（芯片架构） | `110.84 tok/s` | **`116.63 tok/s`**（decode **`128.40`**, `AL 3.38`） | `81.13 tok/s`（`AL 1.77–1.82`） | 盈亏平衡点 `AL ≈ 3.4` |
| 低可预测中文事实（`04_zh_factual`） | `~118 tok/s` | `50.22 tok/s`（`AL 1.82`, accept `12%`） | — | 诚实下界 |
| **1M 双针 NIAH（`1,018,062` tok）** | `~70–82 tok/s` | **`94.80 tok/s`**（`AL 3.25`, `10.55 ms/tok`） | OOM | 520K/965K 双针全命中，`60.44 GiB` 零 OOM |

---

## 4. 复现命令

```bash
# 推荐主力：Mixed INT4/INT8 + DFlash2 + 1M 原生 BF16 KV（Peak VRAM 60.44 GiB）
bash configs/sglang/start-sglang-p2-mixed-dflash2-1m.sh

# 验证 10 项正确性（含 32K/128K/250K NIAH）与 3 领域 DFlash2 吞吐
python3 scripts/sglang/correctness_suite.py --url http://127.0.0.1:30000 --model Qwen4-35B-A3B --out /tmp/corr.json
python3 scripts/sglang/bench_dflash_domains.py --url http://127.0.0.1:30000 --model Qwen4-35B-A3B --max-tokens 256 --out /tmp/dom.json
python3 scripts/sglang/run_gate3_1m.py --url http://127.0.0.1:30000 --model Qwen4-35B-A3B --out /tmp/1m.json
```
