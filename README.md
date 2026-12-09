# homelab-cdna2

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![GPU](https://img.shields.io/badge/GPU-AMD%20Instinct%20MI210-red)](https://www.amd.com/en/products/accelerators/instinct/mi200/mi210.html)
[![ROCm](https://img.shields.io/badge/ROCm-10.2.0%20%7C%207.2.4-ee0000)](https://rocm.docs.amd.com)
[![SGLang](https://img.shields.io/badge/SGLang-main%20fork%20%2B%20DFlash2-00b894)](https://github.com/jdjingdian/sglang/tree/mi210-gfx90a)
[![vLLM](https://img.shields.io/badge/vLLM-0.33.0rc1%20(archive)-4b8bbe)](docs/performance.md)
[![Python](https://img.shields.io/badge/Python-3.12-3776ab)](https://www.python.org)
[![Status](https://img.shields.io/badge/status-W8A8%20vs%20MoE4%20A%2FB%20verified-brightgreen)](results/2026-12-09-qwen4-w8a8-vs-moe4-quality-ab.md)
[![Stars](https://img.shields.io/github/stars/jdjingdian/homelab-cdna2?style=social)](https://github.com/jdjingdian/homelab-cdna2/stargazers)

在单张 **AMD Instinct MI210（CDNA2 / `gfx90a`，64 GiB HBM2e，无原生 FP8/INT4 MFMA）** 上，把 **Qwen4-35B-A3B** 从“勉强点亮”一步步优化到 **256K 7,000+ tok/s Prefill、105–120 tok/s 非投机 Decode、136–318 tok/s DFlash2 单流 / 295–428 tok/s 四并发、1M 原生 BF16 KV 零 OOM 共存**，并完成 **964 题四支柱量化质量 A/B 评测** 的完整可复现工程记录。

- **当前主线推理栈**：[`jdjingdian/sglang`](https://github.com/jdjingdian/sglang/tree/mi210-gfx90a)（基于上游 SGLang `main` 的 `mi210-gfx90a` 分支，ROCm 10.2.0 / PyTorch 2.14 / Triton 3.9，禁用 AITER/FlyDSL，14 个原子补丁同步归档于 [`patches/sglang-rocm102/`](patches/sglang-rocm102/)）。
- **历史对照推理栈**：vLLM 0.33（ROCm 7.2.4，完成 25 轮内核调优 + MTP N=1）；llama.cpp GGUF 作为回退。

---

## 一、现状总览：从起点到今天的跨越（200W 主口径，单卡 64 GiB HBM2e，原生 BF16 KV）

| 指标 | 起点基线（2026-12-06） | 现状终态（2026-12-09） | 累计提升 | 达成路径 |
|---|---:|---:|---:|---|
| **256K Prefill** | `841` *(llama.cpp)* / `1,218` *(vLLM 1M 档)* / `2,542` *(vLLM 256K)* | **`6,956–7,026 tok/s`** *(300W 满频 `8,770`)* | **2.76× – 5.77×** | QSA Indexer 分块 BF16 GEMM + `R=2` Tile-Union + `int32` AGPR MoE + TunableOp |
| **32K Prefill** | `~1,300` *(vLLM 1M 档)* / `4,128` *(离线 32K)* | **`7,818 tok/s`** *(300W 满频 `9,866`)* | **1.89× – 6.01×** | 同上，全面反超 vLLM 25 轮（`7,489`） |
| **1M 原生 BF16 KV Prefill** | `~1,200` *(外推)* / `1,734` *(vLLM 初通)* | **`5,169–5,299 tok/s`** *(双针 NIAH 全中)* | **3.06×** | SGLang 纯 Triton Indexer/QSA + 原生 BF16 KV |
| **非投机单流 Decode** | `8.6` *(vLLM eager)* / `35.0` *(SGLang Gate 1)* / `83.5` *(vLLM)* | **`105.5`** *(W8A8)* / **`119.6 tok/s`** *(MoE4-Dense8)* | **3.01× – 3.41×** *(vs SGLang Base)* | 无屏障 HIP HC + 位精确 FP4 伪量化 + Skinny GEMV + 零排序 Mega MoE |
| **DFlash2 投机单流 (`block_size=8`)** | `gfx90a` 不可用（被 `gfx950/CUDA` 门控锁死） | **数学 `196–212` / 代码 `136.5` / 结构化 `250–318 tok/s`** | **1.8× – 3.0×** *(vs 非投机)* | 解锁 `gfx90a` 全量 Target+Draft CUDA Graph + 融合 GroupedConv+RMSNorm |
| **4 并发 DFlash2 聚合 (`bs=4`)** | 未打通 | **W8A8 (160W) 均值 `295.6` / 峰值 `428 tok/s`** | **3.5× – 5.1×** *(vs 单流)* | `max_running_requests=4` + W8A8 `M=32` 原生 INT8 MFMA |
| **1M 原生 BF16 KV + DFlash2** | OOM（硬超显存 ~5.4 GiB） | **`1,188,992` KV · Decode `94.8 tok/s` · Peak `60.44 GiB`** | **从不可能到零 OOM** | 混合量化 `MoE4-Dense8`（权重 `36.54 → 20.81 GiB`，省 `15.73 GiB`） |
| **256K 生产模式 HBM KV 容量** | `463,168` *(SGLang 默认 `max_req=8`)* | **W8A8 `751,616` (+62%) / MoE4 `1,403,648` tokens** | **+62% / +203%** | `--mem-fraction-static 0.89 --max-running-requests 4`（省 `2.40 GiB` SSM 缓冲） |

---

## 二、完整演进路线：每一步做了什么、提升了多少

### 阶段 1：2026-12-06 — 12-07｜vLLM 0.33（ROCm 7.2.4）从点亮到 25 轮算子极限

目标是把官方 `Qwen/Qwen4-35B-A3B-FP8`（60.2 GB）在无 FP8 MFMA 的 CDNA2 单卡上跑通并压榨出确定性算子极限（详档见 [docs/performance.md](docs/performance.md) 与 [docs/progress/2026-12.md](docs/progress/2026-12.md)）：

| 步骤 | 做法与核心改动 | 实测提升（200W 主口径，除非另注） | 留档报告 |
|---|---|---|---|
| **1.1 模型点亮与 W8A8 转换** | 编写 `convert_qwen4_fp8_to_w8a8.py`，仅将路由专家转为 per-channel INT8（保留 FP8 PLE `20.5 GiB` pinned host offload 与其余 BF16），解决 `Qwen4Exp` 架构映射与 `tiktoken.model` 缺失 | 摆脱 `--enforce-eager`（`8.6 tok/s`），开启 CUDA Graph 达成 **256K Prefill `2,542` / Decode `83.5 tok/s`** | [2026-12-06-256k](results/2026-12-06-qwen4-w8a8-256k.md) |
| **1.2 定位 1M 档慢路径并修复 Indexer** | 发现 `max_model_len=1M` 使 256K 暴跌至 `1,218`（32K 跌至 `1,300`）：根因是 `qsa_select_paged_tokens` 按页表满容量打分；改为传入批次真实 `num_columns = cdiv(max_seq_len, 4)` | **1M 档 256K `1,218 → 3,776`（+210%）**，32K `1,300 → 5,837`（+349%），首次跑通 1M 全窗口 `1,734` | [indexer-fix](results/2026-12-06-qwen4-qsa-indexer-fix.md) |
| **1.3 MoE 8192 Tile 补全** | 内置 MI210 JSON 只覆盖到 `4096`，`8192` chunk 回退默认坏 tile；新增 `8192` 专用配置 | MoE kernel `-12.5%`；256K `3,776 → 3,832`，32K `5,837 → 5,959` | [kernel-tuning](results/2026-12-06-qwen4-prefill-kernel-tuning.md) |
| **1.4 QSA `R=2` Tile-Union + `int64` 寻址修复** | 相邻两行共享选中 block 并集一次完成 masked online softmax，修掉 `physical_page * stride` int32 溢出与 stride/前 2048 token 质量 bug | 32K `+7.4~8.1%`（`6,400`），256K `+2.3~4.7%`（`3,963`）；验证 2 bf16 ulp 数值等价 | [tile-union](results/2026-12-06-qwen4-qsa-tile-union-prototype.md) / [quality-gate](results/2026-12-07-qwen4-quality-gate.md) |
| **1.5 QSA Indexer 分块 BF16 GEMM (`BN=128`)** | 256K profile 显示旧 indexer 占 **49.9%** 耗时；重写 `qsa_indexer_gemm.py`，`BLOCK_M=32` 共享 K tile + BF16 `tl.dot`（`BN=128` 再提速 `2.4–2.8×`） | **256K `3,963 → 5,693`（+48%，首次破 5K）**，**1M `1,734 → 4,025`（+132%）**，单核提速 `16.2×` | [indexer-gemm](results/2026-12-07-qwen4-qsa-indexer-gemm.md) |
| **1.6 TunableOp + Triton Union Build + MoE/HC 打包** | 预调 `PYTORCH_TUNABLEOP` CSV（`+5.1%`）、把 `_build_union` 内核化为单 launch Triton `tl.sort`（`8.5×`）、真实路由扫描 MoE `BM64/BN128`（`+1.46%`）+ 打包 `QWEN4_HC_FAST` / `FUSED_MOE_ACTQUANT`（`+1.40%`） | **200W 推至 32K `7,489` / 256K `7,015 tok/s`（TTFT `37.0s`）** | [200w-baseline](results/2026-12-07-qwen4-200w-baseline.md) / [hcfast-bundle](results/2026-12-07-qwen4-hcfast-actquant-bundle.md) |
| **1.7 Decode 调优与 MTP N=1 摸顶** | QSA `partial_warps 4→2` + MoE `M=1` tile（`81.33 → 84.00`）；启用 `MTP N=1` + `M=2` MoE tile + `util=0.985`（1M KV `1,068,380`） | 160W Decode **`80.14 → 96.45 tok/s`（+20.4%，accept `82.9%`）**；确认 vLLM 0.33 缺失 Qwen4 DFlash2 target taps，决定切入 SGLang | [decode-opt](results/2026-12-07-qwen4-decode-opt.md) / [mtp-n1](results/2026-12-07-qwen4-mtp-n1.md) |

> 同时留下两项重要**负结果经验**：① `fp8 KV` 在无 FP8 ALU 的 `gfx90a` 上软件模拟令 256K prefill 暴跌 `2.9×`；② 早期通用 Triton Dense INT8 核令 decode 倒退 `-12%`（后续在阶段 3 通过 CDNA2 专属三段核彻底逆转）。

---

### 阶段 2：2026-12-08｜迁入 SGLang ROCm 10.2：Phase 1 六轮算子优化 + 1M 验收 + 全功耗散热曲线

新建独立 venv（ROCm 10.2.0 / PyTorch 2.14 / Triton 3.9，禁用 AITER/FlyDSL），基于原生支持 Qwen4 DFlash2 target taps 的 SGLang [PR #55182](https://github.com/sgl-project/sglang/pull/55182) 完成 6 轮原子级算子迭代（全部 10/10 正确性验收，200W 主口径，`262,144` tok 单流非投机，补丁见 [`patches/sglang-rocm102/0001..0008`](patches/sglang-rocm102/)）：

| 轮次 | Patch | 核心改动 | 256K Prefill | 256K Decode | ITL | Peak VRAM |
|---|---|---|---:|---:|---:|---:|
| **Base** | `0001`–`0002` | `gfx90a` 编译适配（C++20/48KB LDS）、auto-triton、FP8 PLE decode（无 TileLang，Indexer 退化 FP32 `einsum`） | `4,637.1` | `35.03` | `28.55 ms` | `59.61 GiB` |
| **P1-R1** | `0003` | 纯 Triton BF16 MFMA QSA Indexer MQA（`10.6×` prefill / `4.3–15.3×` decode） | `5,680.6` **(+22.5%)** | `37.58` (+7.3%) | `26.61 ms` | `59.61 GiB` |
| **P1-R2** | `0004` | `fused_moe_kernel` `tl.int32` AGPR 原地累加 + MI210 `triton_3_9_0` 双 `up`/`down` JSON | `6,426.8` **(+38.6%)** | `38.57` (+10.1%) | `25.93 ms` | `59.61 GiB` |
| **P1-R3** | `0005` | 移植调优 PR `#55190` 原地 Split-K QSA decode（`13.7×`）+ 预解析分页 `R=2` Tile-Union prefill（消除 `pack_kv`） | `6,676.9` (+44.0%) | `41.59` (+18.7%) | `24.04 ms` | **`57.55 GiB` (−2.06)** |
| **P1-R4** | `0006` | 替换 3 道 `acq_rel` 自旋屏障 HC mix 为无屏障 HIP 双核（`4.50×`）+ PR `#55191` | `6,789.3` (+46.4%) | **`51.40` (+46.7%)** | `19.46 ms` | `57.55 GiB` |
| **P1-R5** | `0007` | 位精确纯 `int32` 联合 K+V Triton FP4 伪量化（`55.8×`）+ PR `#55858` PLE gate + PR `#55192` 1-D M-RoPE | `6,832.1` (+47.3%) | **`56.44` (+61.1%)** | `17.72 ms` | `57.54 GiB` |
| **P1-R6** | `0008` | ROCm 10.2 `PYTORCH_TUNABLEOP` CSV（140 形状）+ Triton `M=1` Skinny BF16 GEMV + 融合 `shared_expert_gate`（`27.8×`） | **`6,911.1`** *(R1 `7,025.5`)* | **`76.88`** *(R1 `80.98`, **+131%**)* | **`12.35 ms`** | **`57.66 GiB`** |

- **32K 反超 vLLM 25 轮**：Prefill **`7,817.6`**（vs vLLM `7,489`）、Decode **`85.84`**（vs vLLM `84.0`）；**1M 原生 BF16 KV 完整验收**（`1,122,752` KV，`1,018,062` tok 双针 NIAH 全命中，Prefill **`5,299.2`** / Decode **`70.02`**，Peak VRAM `62.76 GiB`）。
- **全功耗散热曲线（160W / 200W / 250W / 300W 满扇实测）**：300W 下 32K 达 `9,866` / 256K 达 `8,770 tok/s`，但满扇 40s HBM2e 即触 `92°C` 保护（核心仅 `90°C`）；Decode 在 `≥200W` 零增益，**确认 `200W` 为长期甜蜜点（夜间静音 `160W` Decode 零损失）**。详见 [Phase 1 & 散热报告](results/2026-12-08-qwen4-sglang-rocm102-phase1-and-power.md)。

---

### 阶段 3：2026-12-08｜SGLang Phase 2：Mega MoE + 混合 INT4/INT8 + `gfx90a` DFlash2 + 1M 共存

在 Phase 1 基础上继续攻克 CDNA2 单流 Decode 带宽墙与 DFlash2 门控（补丁 [`0009..0012`](patches/sglang-rocm102/)，详档见 [Phase 2 报告](results/2026-12-08-qwen4-sglang-megamoe-mixed-dflash2.md) 与 [KV 量化 ROI 报告](results/2026-12-08-qwen4-kv-quant-roi.md)）：

| 轮次 | Patch | 核心改动 | 关键收益（200W, 原生 BF16 KV） |
|---|---|---|---|
| **P2-R1** | `0009` | HIP 融合 GDN `in_proj_qkvz+ba`（省 30 launch）+ 单归约 `N<=16384` Skinny GEMV（`1,082–1,390 GB/s`）+ 纯 Triton `moe_fused_gate` 路由（`14.8→4.0 us`）+ split-D 小 `M` SiLU | 消除小批发射与路由瓶颈，为 Mega MoE 铺平道路 |
| **P2-R2** | `0010` | **单卡零排序融合 Mega MoE INT8（`M<=6`）**：彻底省去 `align/sort/quant/silu/sum`（每步少 240 次发射，独立 `53.1→25.4 us = 2.09×`，`cos=1.000000`） | **W8A8 非投机 Decode 飙升**：4K **`86.9 → 105.5`**（**+21.3%**）、32K **`104.5`**、256K **`91.7–96.5`**；4K `c=5` 达 **`238.3 tok/s`**（`153.5W`） |
| **P2-R3** | `0011` | **混合量化 `MoE4-Dense8` + CDNA2 专属核**：路由专家 INT4-G128（无借位 SWAR `sdot4` Mega MoE `23.2 us` + 片上 `uint4` INT4→INT8 拆包走 181-TOPS INT8 MFMA Prefill `2.49×`）+ 稠密投影 INT8 三段核（彻底逆转 12-06 `-12%` 负结论） | GPU 权重 **`36.54 → 20.81 GiB`（省 `15.73 GiB`）**；非投机 Decode 破 **`119.6`**（4K）/ **`118.2`**（32K）/ **`103.9–106.6`**（256K）；`mem_frac=0.85` 即原生分配 **1.67M** BF16 KV |
| **P2-R4** | `0012` | **解锁 `gfx90a` DFlash2（`block_size=8`）全量 CUDA Graph**：4 文件 16 行解除 5 处 `gfx950/CUDA` 门控，启用纯 Triton verify 采样 + 融合 `DFlashGroupedConv+RMSNorm` | 100% Target+Draft `backend=full` CUDA Graph；真实无重复提示词**数学 `196–212` / 代码 `136.5` / 英文散文 `116.6–128.4` / 结构化 `250–318 tok/s`**；**历史性达成单卡 64 GiB 1M 原生 BF16 KV + DFlash2 零 OOM 共存**（`1,188,992` KV，1M Decode **`94.8 tok/s`**，Peak `60.44 GiB`） |
| **KV ROI** | — | 定量测算 QSA 稀疏分页 KV 带宽占比（每步仅读 40 MiB，<0.4%） | 正式结案：**坚持原生 BF16 KV**（FP8 prefill −2.9×，INT8 稀疏分页反慢 4–5×） |

---

### 阶段 4：2026-12-08 — 12-09｜迁至上游 SGLang `main` Fork + KV 扩容 + 四支柱质量/吞吐 A/B 最终选型

1. **完整移植至最新上游 `main`（[`jdjingdian/sglang@mi210-gfx90a`](https://github.com/jdjingdian/sglang/tree/mi210-gfx90a)）**：无损迁移全部 12 个补丁，并补齐 2 个上游 `main` 适配提交（归档为 [`0013`](patches/sglang-rocm102/0013-fix-mi210-main-wire-QSA-multi-group-pending-ring-Qwe.patch)–[`0014`](patches/sglang-rocm102/0014-fix-mi210-qwen4-preserve-special-tokens-for-Qwen4-re.patch)）：
   - `4343eabcbd`：移植 QSA 多组 pending ring（`qsa_ring_size` 支持 DFlash2 `block_size=8`）、接入 Qwen4 `aux_hidden_states` 捕获、修复 `quark` `use_aiter()` 保护；
   - `c79830bfaa`：在 `serving_chat.py` 为 `qwen4` 推理/工具解析器保留特殊控制 token（`skip_special_tokens=False`），修复 `Qwen4Tokenizer` 截断 `</think>` 导致 `content` 为空的问题。
2. **显存预算优化（省出 `2.40 GiB` SSM 缓冲）**：将 DFlash2 模式下的 `--max-running-requests` 从默认 `8` 收紧至 `4` 并设 `--mem-fraction-static 0.89`，使 `W8A8 + DFlash2` 原生 BF16 KV 容量从 `463,168` 暴增至 **`751,616` tokens（+62%）**（`MoE4 + DFlash2` 达 **`1,403,648` tokens**），同时保留 `5.2–6.1 GiB` 显存余量。
3. **四支柱量化质量与吞吐 A/B 评测（`W8A8-INT8` vs `MoE4-Dense8`，完整报告见 [2026-12-09 A/B 报告](results/2026-12-09-qwen4-w8a8-vs-moe4-quality-ab.md)）**：

| 评测维度 | Model A (`W8A8-INT8` + DF2, 160W) | Model B (`MoE4-Dense8` + DF2, 200W) | 统计差值 / 结论 |
|---|---:|---:|---|
| **Pillar 1：KL / PPL（4,543 tokens, 4 域）** | PPL `3.3738`（基线） | PPL `3.4263` (`+1.555%`) | `KL 中位 0.0131`，Top-1 一致 `91.99%`（代码 `97.24%`） |
| **Pillar 2：HumanEval (164)** | **`96.34%`** (`158/164`, `4m58s`) | **`96.34%`** (`158/164`, `10m56s`) | `0.00 pp`, `McNemar p = 1.000` |
| **Pillar 2：IFEval (`strict`, 199 配对)** | **`72.86%`** *(非截断 `79.66%` ≈ 原版 FP8 `79.8%`)* | **`71.36%`** *(非截断 `79.77%`)* | `-1.51 pp`, `p = 0.728`；MoE4 输出长 `+8.2%`、截断多 `5` 题 |
| **Pillar 2：MATH-500 (`math-verify`, 433)** | **`97.92%`** (`424/433`, 非截断 `98.83%`) | **`97.00%`** (`420/433`, 非截断 `98.13%`) | `-0.92 pp`, `p = 0.344`；MoE4 输出长 `+5.2%` |
| **Pillar 2：C-Eval (52 科×3, 156)** | **`91.03%`** (`142/156`, 非截断 `94.67%`) | **`91.67%`** (`143/156`, 非截断 `95.33%`) | `+0.64 pp`, `p = 1.000` |
| **Pillar 3：124K & 250K RULER** | **`4 / 4 (100%)`** | **`4 / 4 (100%)`** | `0.00 pp`，超长上下文检索完全一致 |
| **Pillar 4：OpenCode 8 真实代码仓库** | **`8 / 8 (100%)` · `708.2s`** | **`6 / 8 (75%)` · `1,198.0s` (+69%)** | **W8A8 完胜**：MoE4 在 `t03`/`t06` 陷入冗长 `<think>` 循环超时 |
| **外部双盲裁判 (`deepseek-v4-pro`)** | **4 胜** | 1 胜（平局 3） | **W8A8 4 : 1 : 3 胜出**，端到端工程稳定性显著更高 |
| **全集 964 题汇总** | **`91.39%`** | **`90.56%`** | `-0.83 pp`, `McNemar p = 0.358`（单轮知识无显著掉点） |
| **DFlash2 实测解码日志（4,039 Batch）** | `bs=1`: **`131.7`** / `bs=4`: **`295.6 tok/s`** (`160W`) | `bs=1`: **`107.5`** / `bs=4`: **`112.4 tok/s`** (`200W`) | **并发 `bs=4` MoE4 反慢 `2.63×`**（`M=32>8` 触发全 256 专家整层解包） |

> **最终选型结论**：
> - **日常生产主力（256K + OpenCode Agent + 并发 + 未来 HiCache L2）→ 首选 `W8A8-INT8 + DFlash2`**（近乎原版 FP8 无损精度、OpenCode 100%、`bs=4` 295–428 tok/s、751K 原生 BF16 KV）。
> - **单卡 1M 原生 BF16 KV + DFlash2 专职档 → `MoE4-Dense8 + DFlash2`**（单卡 64 GiB 唯一零 OOM 方案，但需规避并发 `bs>=2` 并期待后续 BF16 激活感知校准 + `M>8` 按激活专家拆包核补齐）。

---

## 三、当前推荐配置与环境

| 项 | 主线配置（SGLang ROCm 10.2） | 历史对照配置（vLLM 0.33） |
|---|---|---|
| GPU | AMD Instinct MI210，`gfx90a`，64 GiB HBM2e，**200W**（夜间静音 `160W`） | 同左 |
| 主机 | Ubuntu 24.04，kernel 6.8，EPYC 7402P 24 vCPU，64 GiB RAM（后续规划 96 GiB + NVMe/iSER HiCache） | 同左 |
| ROCm / PyTorch / Triton | 独立 venv `/home/magicdian/sglang-rocm102`：ROCm 10.2.0 / PyTorch 2.14.0 / Triton 3.9.0（禁用 AITER/FlyDSL） | 系统 ROCm 7.2.4 / PyTorch 2.13 / `vllm 0.33.0rc1` |
| 引擎源码 | [`jdjingdian/sglang@mi210-gfx90a`](https://github.com/jdjingdian/sglang/tree/mi210-gfx90a)（`c79830bfaa`，补丁 `0001..0014`） | `vllm 0.33` + `scripts/` 调优插件 |
| 主力模型 | `local-Qwen4-35B-A3B-W8A8-INT8`（256K 主力）或 `local-Qwen4-35B-A3B-MoE4-Dense8`（1M 共存）+ `RadixArk-Qwen4-35B-A3B-DFlash2-draft` | `local-Qwen4-35B-A3B-W8A8-INT8` |
| 上下文与 KV | 256K 主力：`751,616` (W8A8) / `1,403,648` (MoE4) 原生 BF16 KV；1M 档：`1,188,992` (MoE4+DF2) | 1M 档：`1,139,620`（非投机）/ `1,068,380`（MTP N=1） |

```mermaid
flowchart TB
  subgraph VM["Ubuntu 24.04 · 24 vCPU · 62 GiB usable RAM"]
    subgraph SGL["SGLang main fork (mi210-gfx90a) · ROCm 10.2 · PyTorch 2.14 · Triton 3.9"]
      M["Qwen4-35B-A3B<br/>W8A8-INT8 (36.5 GiB) 或 MoE4-Dense8 (20.8 GiB)<br/>Zero-Sort Mega MoE · Triton QSA/Indexer · TunableOp"]
      D["DFlash2 Draft (1.25 GiB BF16)<br/>block_size=8 · Full Target+Draft CUDA Graph"]
      P["PLE / n-gram table<br/>20.5 GiB FP8 pinned host"]
      K["Native BF16 KV Pool<br/>W8A8: 751K tok | MoE4: 1.40M tok"]
    end
  end
  GPU["AMD Instinct MI210 · 64 GiB HBM2e · gfx90a · 200W (160W 静音)"]
  SGL --> GPU
```

显存预算和架构细节见 [docs/architecture.md](docs/architecture.md)。

---

## 四、仓库结构

```text
homelab-cdna2/
├── README.md
├── CHANGELOG.md
├── patches/
│   └── sglang-rocm102/        # 14 个原子补丁（0001..0014，对应 jdjingdian/sglang@mi210-gfx90a）
├── configs/
│   ├── sglang/                # SGLang Phase 1/2 启动脚本（W8A8 / MoE4 / DFlash2 / 1M）
│   ├── vllm-qwen4-256k.sh     # vLLM 0.33 历史对照配置
│   └── systemd/
├── eval/
│   └── qwen4-quant-ab-20261208/  # 四支柱质量 A/B 套件（KL/EvalScope/250K RULER/OpenCode/双盲裁判）
├── scripts/
│   ├── convert_qwen4_fp8_to_w8a8.py         # 官方 FP8 → W8A8-INT8 转换
│   ├── convert_qwen4_fp8_to_moe4_dense8.py  # 官方 FP8 → MoE4-Dense8 GPU 流式转换
│   ├── sglang/                # SGLang 正确性套件、DFlash2 多域基准、1M Gate3、ROCm 10.2 TunableOp CSV
│   └── ...                    # vLLM 阶段算子微基准与扫描脚本
├── models/
│   └── manifests/             # 官方 FP8 / W8A8 / MoE4-Dense8 / DFlash2-draft manifest 与来源说明
├── docs/
│   ├── architecture.md        # 双栈硬件、软件、显存预算与数据路径
│   ├── performance.md         # 2026-12-06 → 12-09 完整性能演进与测量边界
│   ├── models.md              # 四种模型变体与转换方法
│   ├── reproduce.md           # 从裸机/VM 到服务
│   ├── operations.md          # 启停、健康检查、回滚
│   ├── troubleshooting.md     # 踩坑与修复记录
│   ├── roadmap.md             # 下一步：HiCache L2/L3、M>8 激活专家 INT4 核、BF16 校准
│   ├── decisions/             # ADR 0001–0004
│   └── progress/2026-12.md    # 逐日工程日志
└── results/
    ├── 2026-12-06-*.md        # vLLM 初始基线与早期调优
    ├── 2026-12-07-*.md        # vLLM 25 轮收尾与 MTP N=1
    ├── 2026-12-08-*.md        # SGLang Phase 1/2、160–300W 散热曲线、KV 量化 ROI
    └── 2026-12-09-qwen4-w8a8-vs-moe4-quality-ab.md  # 四支柱质量与吞吐 A/B 选型报告
```

---

## 五、快速开始（SGLang 主线）

完整复现步骤见 [docs/reproduce.md](docs/reproduce.md) 与 [patches/sglang-rocm102/README.md](patches/sglang-rocm102/README.md)：

```bash
# 0. 检查 GPU 健康与功耗墙（推荐 200W；夜间静音 160W）
scripts/check-gpu.sh
sudo rocm-smi --setpoweroverdrive 200 --autorespond y

# 1. 拉取已集成 0001..0014 补丁的 MI210 SGLang 分支
git clone -b mi210-gfx90a https://github.com/jdjingdian/sglang.git

# 2. 生成本地量化模型（二选一：256K 主力选 W8A8；1M+DFlash2 共存选 MoE4-Dense8）
python3 scripts/convert_qwen4_fp8_to_w8a8.py --src <FP8_DIR> --dst <W8A8_DIR>
# 或：python3 scripts/convert_qwen4_fp8_to_moe4_dense8.py

# 3. 启动生产主力（W8A8 + DFlash2, 256K, 751K 原生 BF16 KV）
bash eval/qwen4-quant-ab-20261208/launch-eval-ab.sh w8a8
# 或启动 1M 原生 BF16 KV + DFlash2 专职档（MoE4-Dense8, Peak 60.44 GiB）：
# bash configs/sglang/start-sglang-p2-mixed-dflash2-1m.sh

# 4. 健康检查与 10/10 正确性验证
curl -s http://127.0.0.1:30000/v1/models
python3 scripts/sglang/correctness_suite.py --url http://127.0.0.1:30000 --model Qwen4-35B-A3B --out /tmp/corr.json
```

---

## 六、已知限制与下一步方向

- **HBM2e 散热上限**：单卡 MI210 在 300W 满扇下仅 40s HBM 即触 `92°C` 保护；**200W** 是兼顾性能、噪音与寿命的长期甜蜜点（夜间静音可无缝切换 `160W`，纯 Decode 基本零降速）。
- **`MoE4-Dense8` 当前两条短板**：① `M > 8`（`bs >= 2` + DFlash2）尚缺按实际路由激活专家拆包的 INT4→INT8 核，导致 `bs=4` 吞吐落至 `112 tok/s`（慢于 W8A8 `2.63×`）；② 无激活感知校准的 RTN 4-bit 令 `<think>` 平均冗长 `+3–8%`，复杂多轮编码任务更易超时——后续若继续深挖 MoE4，需走 **官方 BF16 + 全专家覆盖 AWQ/AutoRound 校准 + `M>8` 按激活专家拆包核**。
- **下一步生产演进（详见 [docs/roadmap.md](docs/roadmap.md)）**：
  1. 依托 `W8A8-INT8 + DFlash2` 稳定算子基线，引入 **SGLang HiCache（L2 96GB Host RAM + L3 本地 NVMe / iSER 异步分层缓存）** 解决多轮长会话重复 Prefill；
  2. 探索 **DFlash Draft KV Ring** 与 `M>8` 激活专家 INT4 Verify 核；
  3. 扩展多请求 Tiled Indexer GEMM 以提升高并发长上下文 Prefill。

---

## 文档导航

| 文档 | 内容 |
|---|---|
| [results/2026-12-09-qwen4-w8a8-vs-moe4-quality-ab.md](results/2026-12-09-qwen4-w8a8-vs-moe4-quality-ab.md) | **最新**：`W8A8` vs `MoE4-Dense8` 964 题四支柱质量与吞吐 A/B 选型报告 |
| [docs/performance.md](docs/performance.md) | 2026-12-06 → 12-09 全阶段性能演进总账与测量边界 |
| [docs/architecture.md](docs/architecture.md) | 硬件、SGLang / vLLM 双软件栈、显存与 KV 预算 |
| [docs/models.md](docs/models.md) | 官方 FP8、W8A8、MoE4-Dense8、DFlash2 草稿模型与转换脚本 |
| [docs/progress/2026-12.md](docs/progress/2026-12.md) | 按日细粒度工程推进日志 |
| [docs/reproduce.md](docs/reproduce.md) | 从系统依赖到服务启动 |
| [docs/operations.md](docs/operations.md) / [troubleshooting.md](docs/troubleshooting.md) | 运维启停、回滚与实际排障 |
| [docs/roadmap.md](docs/roadmap.md) | 后续路线图（HiCache、DraftKVRing、BF16 校准、M>8 核） |
| [docs/decisions/](docs/decisions/) | 架构决策记录（ADR） |

---

## 致谢

本项目直接建立在以下开源工作之上（具体版本、补丁与使用点见 [docs/credits.md](docs/credits.md)）：

- [SGLang](https://github.com/sgl-project/sglang)：Qwen4 Day-0 支持（PR `#55182`）、ROCm 纯 Triton QSA/HC/M-RoPE/PLE（PR `#55190`/`#55191`/`#55192`/`#55858`）与 DFlash2 框架（PR `#55399`）。
- [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)：官方 Qwen4 DFlash2 草稿模型（`block_size=8`），已在 `gfx90a` 上实现全量 CUDA Graph 推理与 1M 共存。
- [davetha/mi210-llm-stack](https://github.com/davetha/mi210-llm-stack)：MI210 的 vLLM `gfx90a` 补丁、AITER/CK int8 路径、功耗与测量方法。
- [hyl64/mi210-qwen3.8-inference](https://github.com/hyl64/mi210-qwen3.8-inference)：`gfx90a` 的 W4A16/INT8、DFlash2 草稿与 SGLang/vLLM 集成经验。
- [vLLM](https://github.com/vllm-project/vllm)、[Qwen](https://github.com/QwenLM)、[EvalScope](https://github.com/modelscope/evalscope)、[llama.cpp](https://github.com/ggml-org/llama.cpp)、[AMD ROCm / TheRock](https://github.com/ROCm/TheRock)、[ModelScope](https://modelscope.cn)。

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=jdjingdian/homelab-cdna2&type=Date)](https://star-history.com/#jdjingdian/homelab-cdna2&Date)

## License

代码采用 [Apache-2.0](LICENSE)。模型权重不随仓库分发，使用前请阅读上游模型卡和许可证：Qwen4-35B-A3B 为 Apache-2.0；GGUF 量化版本遵循对应发布者的许可证。
