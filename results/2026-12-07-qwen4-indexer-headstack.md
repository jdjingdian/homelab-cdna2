# Qwen4 indexer scorer 4-head 合并到 dot M 维（实验 #16，200W）

日期：2026-12-07（UTC 07:55–08:18） | GPU：MI210 gfx90a，200W（`power1_cap=200000000` 不变）

## 结论

**kernel 在部分生产行数档达到 ≥10%，但 256K E2E 无收益（+0.006%），不采纳；默认关闭。**

- 新写法把 4 个 indexer head 的 Q 沿 dot 的 M 维堆叠，一次
  `tl.dot((4*BM, 128), (128, BN))`，再按 head 顺序求和；**与逐 head 版本
  bit-exact（logits maxerr 0、top-512 集合一致、visible 一致）**。
- kernel 增益强依赖每次调用的行数：**549 行（256K 尾段生产形状）+2.1%**，
  4096 行 **+11.7%**、7392/8192 行 +7.2%/+7.1%，512 行 +3.6%。
- 256K 目标指标：同场 200W A/B **6,897.9 → 6,898.3 median（+0.006%）**，
  32K **7,359.8 → 7,363.6（+0.05%）**，均 <1% → 回退默认（`VLLM_QSA_INDEXER_HEADS=0`）。
- scorer 只占 4.6% E2E，且 256K 的算力主要落在 ~549 行的尾段 chunk（+2%），
  即使 4096 行档有 +11.7% 也被稀释到 0；与实验 #15 的“tile 方向关闭”结论一致，
  这个算法改动同样不够 1%。

## 设计

`qsa_indexer_gemm.py` 新增 `_qsa_indexer_heads_kernel`（env `VLLM_QSA_INDEXER_HEADS=1`）：

- 当前 kernel：`acc += relu(tl.dot(q_h, keys))`，`h=0..3` 顺序展开，
  每次 dot 的 M=BM（32），K tile（`BLOCK_D×BLOCK_N`）本来就已经只加载一次。
- 新 kernel：Q 按 **m-major** 堆叠成 `(4*BM, 128)`（栈行 `r = m*4 + h`），
  一次 `tl.dot` 得到 `(4*BM, BN)`；`relu` 后
  `reshape (BM,4,BN) → permute (BM,BN,4) → reshape (BM,BN,2,2) → 两次 tl.split`，
  得到 h0..h3，按 `((h0+h1)+h2)+h3` 顺序相加。
- **为什么用 split 而不是 `tl.sum(axis=0)`**：`tl.sum` 走树形归约
  `(h0+h1)+(h2+h3)`，fp32 舍入与顺序累加不同，实测 maxerr **9.5e-07–1.9e-06
  （1 ulp）**；split 顺序累加 maxerr **0**。这是本实验唯一的数值关键点。
- 该版本 Triton（3.8.0）**不支持 3D 张量按首轴整数索引**（`x3[h]` 报
  `unsupported tensor index`），所以必须走 split。
- gate：`NUM_HEADS == 4` 且 `BLOCK_M` 为 2 的幂（`4*BM` 才能作 `tl.arange` /
  dot M）；否则回退原 kernel。生产 `BLOCK_M=32, BLOCK_N=128, warps=4`。

## 扫描表（真实 256K dump，ms median，含 256MB L2 flush）

dump：`/tmp/qsa_indexer_dump.pt`（q 7392×4×128 bf16、columns 61056、visible
59136–60984）。基线 = 部署的 `BM32/BN128/w4`（逐 head）；候选 = split 堆叠版
同样的 `BM32/BN128/w4`（dot M=128）。BM 是 **每 head 的行数**，dot M=4·BM。

| rows | 基线 ms | 堆叠 BM32/BN128/w4 | 增益 | 堆叠 TFLOPS |
|---:|---:|---:|---:|---:|
| 512 | 0.544 | **0.526** | **+3.6%** | 60.9（基线 58.8） |
| **549**（256K 尾段生产） | 0.610 | **0.597** | **+2.1%** | 57.5（基线 56.3） |
| 4096（32K / 早期 chunk） | 5.465 | **4.893** | **+11.7%** | 52.3（基线 46.9） |
| 7392 | 10.677 | **9.956** | **+7.2%** | 46.5（基线 43.3） |
| 8192 | 10.606 | **9.903** | **+7.1%** | 51.8（基线 48.4） |

扫描（split 变体，BM {8,16,32} × BN {64,128} × w {4,8}）的主要替代：

| config | rows=549 | rows=4096 | rows=8192 |
|---|---:|---:|---:|
| **BM32/BN128/w4（选中）** | **0.597 (+2.1%)** | **4.893 (+11.7%)** | **9.903 (+7.1%)** |
| BM16/BN64/w4 | 0.622 (−2.0%) | 5.448 (+0.3%) | 12.099 (−12.3%) |
| BM16/BN128/w4 | 0.696 (−12.4%) | 5.684 (−3.8%) | 11.326 (−6.4%) |
| BM32/BN64/w4 | 0.723 (−15.7%) | 5.651 (−3.3%) | 11.500 (−7.8%) |
| BM32/BN128/w8 | 0.800 (−23.8%) | 6.208 (−12.0%) | 11.937 (−11.1%) |
| BM8/BN128/w4 | 0.914 (−33.3%) | 7.249 (−24.6%) | 14.206 (−25.3%) |

- 所有 `sum` 变体都更慢（BM32/BN128/w4：549 行 0.666 / 4096 行 5.920）且非
  bit-exact，弃用。
- 更大 dot M（BM16→M64、BM32→M128）本身不提速；BM32/BN128 是唯一在所有行数档
  都不慢于基线的组合。`num_stages` 仍无效（无 K 循环）。
- 4096 行档的 +11.7% 是真实的 MFMA 排布收益；但 549 行档只有 +2.1%，而 256K
  尾段（占算力大头）走的正是 549 行档。

## 正确性（质量门）

| 检查 | 结果 |
|---|---|
| logits maxerr（split 变体，5 档 × 12 组合） | **0** |
| finite mask（-inf 位置） | 全一致 |
| top-512 索引集合 | 全一致 |
| `visible_blocks` | 全一致 |
| 公共 API（`qsa_indexer_gemm` heads_stacked True/False，rows 512/4096） | maxerr **0**、top-512 一致 |

`sum` 变体 maxerr 9.5e-07–1.9e-06（1 ulp），因此未采用。

greedy smoke：4096-token 固定 prompt、32 token；heads=1 与 heads=0 各跑一次
结果不同，但**同一 heads=0 配置连跑 3 次输出也各不相同**
（`1. SR-IOV…` / `16.1. SR-IOV…` / `16. SR-IOV…`），是 autoloop 已记录的
union/top-k near-tie 噪声底，与本改动无关。算子 logits bit-exact、top-512 集合
一致，grid 内每个 program 独立，改动不引入跨请求状态。

## 同场 200W E2E

服务配置：其他不变（Triton union build + indexer paged BN128 + MoE tuned +
TunableOp CSV，chunk 8192，1M，0.95）；`VLLM_QSA_INDEXER_HEADS` 是唯一变量。

| 场景 | pre（heads=0，3 次） | post（heads=1，3 次） | 变化 |
|---|---:|---:|---:|
| 32K 热 prefill | 7370.8 / 7359.8 / 7349.0，median **7359.8** | 7365.8 / 7363.6 / 7350.9，median **7363.6** | **+0.05%** |
| 256K prefill | 6940.1 / 6897.9 / 6872.1，median **6897.9**（TTFT 37.33/37.56/37.70 s） | 6954.0 / 6898.3 / 6855.5，median **6898.3**（TTFT 37.26/37.56/37.80 s） | **+0.006%** |

（32K 首轮 warmup 未计入：pre 7396.7 / post 6610.6；post 的 warmup 偏低是首次
请求为新 kernel 付 Triton JIT，落盘后不再付。256K 起始 HBM 66–78°C，均 ≤85°C。）

- 按目标指标 **256K ≥1% 才采纳**：实测 +0.006%，**不采纳**。
- 32K 也只有 +0.05%（scorer 占 4.6% E2E，且 32K 的 4096/8192 行档 +7~12% 只值
  ~0.3–0.5%，实际被测量噪声淹没）。
- post 臂确认真的用了新 kernel：Triton cache 里有 40 个
  `_qsa_indexer_heads_kernel` 编译产物，`/proc/PID/environ` 含
  `VLLM_QSA_INDEXER_HEADS=1`。

## 回退与最终状态

- `qsa_indexer_gemm.py` 保留新 kernel 与 env 开关，**默认 0**（未设 env 时走原
  逐 head kernel）；服务重启时不再传 `VLLM_QSA_INDEXER_HEADS`。
- 原文件备份 `qsa_indexer_gemm.py.bak.20261207-headstack`（md5 `39d73f3f`）；
  新文件 md5 `aead6cab`；仓库 `patches/qsa_indexer_gemm.py` 与 venv 完全一致。
- 恢复后确认：`/health` **200**，32K 7357.9（r2；r1 7281.9 紧跟 warmup）、
  256K median **6919.2**（6945.2 / 6893.2），与实验前基线一致。
- 200W 不变（`power1_cap=200000000`）；dmesg `amdgpu.*fault` **12**（实验前也是 12，
  均为 12-07 04:48 离线测试遗留），无新 fault；GPU lock 已释放。
- 回退到原始文件：`cp qsa_indexer_gemm.py.bak.20261207-headstack qsa_indexer_gemm.py`
  （不需要，默认已不生效）。

## 产物

- `homelab-cdna2/scripts/bench_qsa_indexer_headstack_200w.py`（扫描/正确性）
- `homelab-cdna2/patches/qsa_indexer_gemm.py`（含新 kernel + env 开关，默认 0）
- `homelab-cdna2/patches/qsa-indexer-headstack.diff`
- 原始数据 `/tmp/qsa_indexer_headstack_200w.json`（512/4096/7392）、
  `/tmp/qsa_indexer_headstack_200w_549-8192.json`、`/tmp/headstack_sweep*.log`；
  E2E 日志 `/tmp/ab15-h16pre-out.txt`、`/tmp/ab15-h16post-out.txt`、
  `/tmp/ab15-h16final-out.txt`

## 建议

- **关闭 scorer 的 “合并成一次大 GEMM” 方向**：K tile 本来就已经复用，合并只
  改 MFMA 的 M 排布，收益强依赖行数；生产 256K 尾段是 549 行，只有 +2%。
- 若将来 chunk/工作区调整让单次 scorer 行数稳定在 4096+，这条路径可以重新评估
  （kernel +11.7%，bit-exact，零风险）。
- 真正能改变 scorer 占比的只能是对 549 行档也有效的改动（例如减少 logits 写回
  或与 top-k 融合，但 #10 已判 top-k 融合上限 <1%）。

---

# 组合实验 16b：logits workspace 512MB + head-stack（200W）

日期：2026-12-07（UTC 08:21–08:39） | 同上环境，200W 不变

## 结论

**无收益（256K −0.23%），不采纳；已回退 128MB / heads=0。**
512MB workspace 把 256K 尾段的 scorer 行数从 549 提到 **~2198**，该档 head-stack
kernel 确实快 **+11.2%**，但同场 E2E **256K 6,889.1 → 6,873.1（−0.23%）**、
32K 7,389.6 → 7,376.2（−0.18%），反而略降。原因是 scorer 只占 4.6% E2E
（+11% kernel 的上限约 +0.5%），而 512MB 工作区带来可恢复的 allocator OOM 与
更大的临时分配开销，抵消了收益。1GB 档未试：512MB 已不满足“无 OOM”前置条件。

## workspace / KV

- `VLLM_QSA_LOGITS_WORKSPACE_MB`（测试期把 `qsa.py` 的
  `_LOGITS_WORKSPACE_BYTES` 改成 env 覆盖，默认 128MB）。
- 512MB ⇒ 256K 尾段 `rows_per_chunk = 512MB/(61056×4) ≈ 2198`（原 128MB ⇒ 549）；
  1GB 理论 ≈ 4396。
- **KV cache size 两臂都是 1,137,527 tokens**（`GPU KV cache size`），
  ≥ 1,048,576，未因 workspace 变小；startup 的 profile run 未分配满工作区。
- **异常**：512MB 臂在 256K r1（08:30:16）出现一次
  `HIPCachingAllocator ... OOM ... trying to allocate 505,413,632 bytes
  (free: 0)`；torch 回收缓存后重试成功，请求正常完成，服务未崩。这仍是
  “无 OOM”门限不满足，因此没有继续 1GB。

## kernel（新行数档，含 L2 flush）

| rows | 逐 head 基线 | head-stack | 增益 | maxerr / top-512 / vis |
|---:|---:|---:|---:|---|
| 549 | 0.620 ms | 0.644 ms | −3.8%（小样本噪声，前一测 +2.1%） | 0 / ✓ / ✓ |
| **2196**（512MB 尾段） | 2.842 ms | **2.555 ms** | **+11.2%**（53.7 vs 48.3 TFLOPS） | 0 / ✓ / ✓ |
| **4392**（1GB 尾段） | 5.997 ms | **5.357 ms** | **+12.0%**（51.3 vs 45.8 TFLOPS） | 0 / ✓ / ✓ |

组合后数值仍 **bit-exact（maxerr 0、top-512 集合一致、visible 一致）**：workspace
只改变每调用行数，逐行/逐 head 数学不变。

## 同场 200W E2E

| 场景 | 旧：128MB + heads=0（3 次） | 新：512MB + heads=1（3 次） | 变化 |
|---|---:|---:|---:|
| 32K 热 | 7396.4 / 7389.6 / 7380.0，median **7389.6** | 7371.8 / 7387.1 / 7376.2，median **7376.2** | **−0.18%** |
| 256K | 6942.8 / 6889.1 / 6849.5，median **6889.1**（TTFT 37.32/37.61/37.83 s） | 6849.7 / 6905.7 / 6873.1，median **6873.1**（TTFT 37.83/37.52/37.70 s） | **−0.23%** |

（32K 首轮 warmup 未计入：旧 7376.1 / 新 5285.6；新臂 warmup 明显偏低，是首次
分配 512MB logits 时 allocator 扩容/回收的一次性开销。）

## 决策与回退

- 256K 目标 **<1%** ⇒ 不采纳。`qsa.py` 已从
  `qsa.py.bak.20261207-ws` 恢复为原文件（md5 `4ab963b5`，常量回到
  `128 * 1024 * 1024`），env 开关不保留。
- 服务以旧配置重启：**128MB + heads=0**，KV **1,137,527**、`/health` 200、
  200W（`power1_cap=200000000`）、dmesg fault **12** 不变、无 OOM。
- 恢复后 sanity：32K 7386.6 / 7383.6（median **7385.1**）、256K 6939.9 / 6895.1
  （median **6917.5**），与 pre 一致。
- 1GB 不做的理由：512MB 已出现可恢复 allocator OOM，且 E2E 为负；1GB 只会放大
  分配压力，且 head-stack 在 4392 行相对 2196 行只多 ~0.8 个点（+12.0% vs
  +11.2%），上限仍 <1%。

## 产物

- 原始数据 `/tmp/ab15-h16bpre-out.txt`、`/tmp/ab15-h16b512-out.txt`、
  `/tmp/ab15-h16bfinal-out.txt`；`/tmp/ws_check.py`（新行数档正确性/计时）
- 测试期改动已回退：`qsa.py` = `qsa.py.bak.20261207-ws`（md5 `4ab963b5`）
- head-stack 代码（`qsa_indexer_gemm.py` + `VLLM_QSA_INDEXER_HEADS`，默认 0）
  保持实验 #16 状态不变
