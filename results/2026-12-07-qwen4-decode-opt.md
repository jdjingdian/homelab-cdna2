# Qwen4 decode 优化（200W，2026-12-07）

单请求、无 MTP、`max_num_seqs=1`、cudagraph、200W。目标 decode **150 tok/s**，
本轮前实测（2K prompt / 128 output / greedy）**81.3 tok/s**。

## 结论

- **采纳（+3.3%）**：decode **81.33 → 84.00 tok/s**（3-run median，
  `(completion-1)/(total-ttft)`；`completion/(total-ttft)` 口径 81.97 → 84.66）。
  两项改动都**逐位相等**，不碰 prefill 已上线配置。
- **32K prefill 无回退**：7,313.7 / 7,478.9（median **7,396**）vs 200W 基线 7,397。
- **150 无 MTP 不可达**：decode 的 11.9 ms/token 里 42% 是 bf16 skinny GEMV、
  25% 是 MoE 块（GEMM+gating+tail）、其余是 QSA/HC/GDN 的小 kernel，
  全是 **launch/延迟受限**。即使 MoE 与 QSA/indexer/HC 各翻倍也只到 ~118 tok/s；
  要到 150 需要 skinny GEMV 再快 ~2.5× 且其余同步减半。**需要 MTP**（见末节）。

## Decode profile（200W）

方法：把服务用 `--profiler-config torch` 起（`PROF=1`），`/start_profile` →
2K prompt + 128 output、greedy、cudagraph 开启 → `/stop_profile`，取 worker 的
`*.pt.trace.json.gz`。用 lm-head 采样 kernel（`ReduceOp<ArgMaxOps>`，每步恰好 1 次）
切出 decode 区间：**125 步、1,868 ms**，186,318 个 kernel 事件。

注意：torch profiler 对每次 kernel 都有额外开销（本 trace 每步 kernel 时间合计
15.36 ms，实测 11.9 ms/step ≈ 1.29× 放大），**比例可信、绝对值偏高**，尤其是
<5 µs 的小 kernel。

### 按 decode step 聚合（kernel 时间 / 每步）

| # | kernel | µs/step | 调用/步 | 中位 µs | 说明 |
|---:|---|---:|---:|---:|---|
| 1 | `wvSplitK_hf_sml<bf16,64,2,16,8,2,1>` | 5,336 | 253 | 8.6 | hipBLASLt GEMV，GDN/HC/共享专家投影 |
| 2 | `fused_moe_kernel` | 1,747 | 80 | 23.7 | routed experts w13 + w2（每层 2 次） |
| 3 | `wvSplitK_hf_sml<bf16,64,1,16,8,4,1>` | 1,046 | 191 | 4.6 | 小 N/K 的 GEMV |
| 4 | `_qsa_sparse_paged_gqa_splitk_kernel` | 811 | 10 | 79.2 | QSA decode 稀疏注意力（10 层） |
| 5 | `moe::topkGating<8,256,4,16,64>` | 760 | 40 | 18.1 | router top-8/softmax，每层 1 次 |
| 6 | `_qsa_mqa_paged_kernel` | 600 | 10 | 53.6 | indexer 1 行打分（640 列） |
| 7 | `fused_recurrent_gated_delta_rule_packed_decode` | 458 | 30 | 13.0 | GDN 单 token 递推 |
| 8 | `_hc_silu_kernel` | 410 | 81 | 4.0 | HC |
| 9 | `_hc_combine_norm_kernel` | 369 | 79 | 4.2 | HC |
| 10 | `topKPerRowDecode<1024,true,false,true>` | 350 | 10 | 34.9 | indexer top-512（1×640） |
| 11 | `elementwise_kernel_manual_unroll` | 349 | 40 | 8.6 | MoE tail |
| 12 | `_hc_gate_mix_kernel` | 322 | 81 | 3.8 | HC |
| 13 | `moe_sum_vec_kernel` | 265 | 40 | 6.1 | routed 输出求和 |
| 14 | `rocclr_copyBuffer` | 220 | 55 | 3.2 | D2D copy |
| — | **合计** | **15,355** | ~1,400 | | profiler 放大 ~1.29× |

### 组件归并（每步占比，按 profiler 值）

| 组件 | ms/step | 占比 |
|---|---:|---:|
| bf16 skinny GEMV/GEMM（全部 `wvSplitK`） | 6.38 | 42% |
| MoE 块（`fused_moe` 1.75 + gating 0.76 + tail 1.40） | 3.91 | 25% |
| QSA 稀疏注意力（splitk 0.81 + merge 0.13 + prepare 0.11） | 1.05 | 7% |
| QSA indexer（打分 0.60 + top-k 0.35 + expand 0.04） | 0.99 | 6% |
| hyperconnection（silu 0.41 + combine 0.37 + gate 0.32） | 1.10 | 7% |
| GDN（递推 0.46 + conv1d 0.13 + fused RMSNorm 0.17） | 0.76 | 5% |
| copy / memset / 其它 | ~1.2 | 8% |

关键读数：

- **权重带宽本应是极限**：每 token 约 3.2 GB bf16/int8 权重 → HBM 1.6 TB/s
  约 2.0 ms；实际 11.9 ms，**~4× 于 roofline**。
- 每步 ~1,400 个 kernel、444 次 bf16 GEMV：单次 4–25 µs，工作量为 1 行，
  时间花在延迟与每次 kernel 的固定开销上，不是算力。
- QSA decode 的 splitk kernel 在配置上是 **16 列 tile / 64 splits**（NVIDIA GB300
  的调参），在 gfx90a 上 64 splits × 2 tile 比 64 列 tile 慢 2.7×。

## 改动（均逐位相等）

### A. QSA sparse decode：`partial_warps` 4→2（ROCm）

文件：`vllm/models/qwen4_exp/amd/ops/qsa.py`，`qsa_sparse_paged_attention()` 的
`base_programs <= small_profile_limit`（decode ≤4 行）分支：

```python
block_n, target_splits, partial_warps = 16, 64, (
    2 if current_platform.is_rocm() else 4
)
```

- tile/split 边界、merge 顺序不变，`num_warps` 只改 CTA 内布局 →
  **bit-exact**：随机真实形状（1×16 heads、2 KV heads、TOPK 2051）输出
  **maxabs 0、neq 0/4096**；w2 与 w8 都是 0 diff。
- 隔离微基准（CUDA graph 内、含 merge）：**98.1 → 68.0 µs（1.44×）**。
- 只影响 decode（prefill 走 `base_programs > 512` 分支，BN64/splits1 不变）。

### B. MoE `M=1` tile 重调

文件：`/home/magicdian/moe-tuned/E=256,N=512,device_name=AMD_Instinct_MI210.json`
的 `"1"` entry（备份 `.bak.20261207-decode`）：

```
BM16/BN16/BK256/G1/w4/s2  →  BM16/BN32/BK256/G8/w2/s2
```

- 真实 decode 形状（M=1、top-8/256 experts、w13+w2）在 CUDA graph 内扫
  228 组合，最快 **55.7 vs 64.8 µs（+14.1%）**；整个 `fused_experts_impl`
  输出 `torch.equal` **逐位相等**（BK 仍为 256，仅 BN/G/w 变化）。
- 只影响 `num_tokens=1`；`7392`/`676`（prefill）entry 未动。

### 试过但未采纳

- **MoE M=1 之外的 tile**：其余 227 组全负或 ≤1%，BM16 是必需（BM32/64 更慢）。
- **GDN 单 token 递推 kernel**（`BV` 16/8/64/128 × warps 1/2/4）：最好 +6%
  （0.46 ms 的 6% ≈ 0.03 ms/step），且改 kernel 配置风险大于收益 → 未做。
- **indexer 1 行打分 kernel**：BN 8/16/32/64/128 × warps 2/4/8 全部
  14.1–18.3 µs，当前 BN32/w4 已最优；top-k（`top_k_per_row_decode` 18.7 µs）
  比 `torch.topk`（27.1 µs）快，无替代。
- **Triton indexer 分块 GEMM 用于 decode**：gate 是 `rows>=32`，1 行用不上；
  强行 padding 到 32 行是多余算力。
- **split 数改成 32 / BLOCK_N 改成 64**：kernel 98→36.6 µs（2.7×），但
  split/merge 顺序变了，合成数据 maxabs 9.8e-4（|out|≈0.03，约 8 bf16 ulp）
  → 不满足逐位/1 ulp 门限，放弃。

## A/B（200W，2K prompt + 128 output，greedy，3 次 median）

| 配置 | run1 | run2 | run3 | median | 相对 |
|---|---:|---:|---:|---:|---:|
| 改前 | 81.25 | 81.33 | 81.47 | **81.33** | — |
| 改后 | 84.14 | 84.00 | 83.92 | **84.00** | **+3.28%** |
| 改后 decode_all | 84.81 | 84.66 | 84.58 | 84.66 | +3.28% |

2K 上下文 decode 与 32K 上下文 decode 一致（32K prompt 同请求 84.58/84.53），
说明 decode 与上下文长度基本无关。

**32K prefill sanity**（200W，32K prompt / 32 out）：

| run | ttft | prefill | decode | 备注 |
|---|---:|---:|---:|---|
| 1 | 4.47 s | 7,313.7 | 84.58 | edge 47 / mem 63 °C |
| 2 | 4.37 s | 7,478.9 | 84.53 | |
| median | | **7,396** | | 基线 7,397 → 无回退 |

## 质量与运维

- 两项 kernel 级**逐位相等**（见上）；服务内 greedy 64-token smoke 连贯。
- `/health` **200**；`dmesg` 无本次新增 fault；power cap 仍 **200 W**
  （`power1_cap=200000000`）；KV **1,137,527**（未变）。
- 服务：`start-qwen4-160w.sh` 默认参数（`FAST=1 ACTQUANT=1 UNION_BUILD=1`），
  日志 `/tmp/qwen4-decode-opt.log`。
- 回退：
  - `cp .../ops/qsa.py.bak.20261207-decode .../qsa.py`
  - `cp .../moe-tuned/E=256,N=512,device_name=AMD_Instinct_MI210.json.bak.20261207-decode <json>`
  - 重启服务。

## 天花板判断：150 需要 MTP

- 当前 84 tok/s = 11.9 ms/token；150 需要 **6.7 ms/token（−44%）**。
- 权重 roofline 是 ~2 ms；剩余 9.9 ms 全是小 kernel 的延迟/固定开销
  （每步 ~1,400 launch、444 个 1 行 GEMV）。
- 乐观分项：MoE 2×（−2.0 ms）、QSA sparse+indexer 2×（−1.0 ms）、HC 2×
  （−0.55 ms）、GDN 2×（−0.38 ms）、其它小 kernel 打包（−0.5 ms）
  → ~7.5 ms ≈ **133 tok/s**，仍到不了 150，且每一项都需要新的融合 kernel。
- **MTP（如 2–3 个被接受的 draft token/步）**把每步的权重读取摊到多个 token，
  GEMV/launch 开销按 ~1/k 摊薄，是最现实的 150 路径。DFlash2 / KV 量化主要省
  KV 带宽，但 2K 上下文 decode 的瓶颈是**权重与 launch**，不是 KV → 单独上
  KV 档位不会把 decode 推过 150。
- 若继续做 no-MTP decode，按投入产出：① 11 个 decode GEMV shape 的专用
  persistent/skinny GEMM（占 42%，上限 ~+20%）；② MoE gating+align+sum tail
  融合（~1.4 ms/step）；③ indexer rows=1 的 score+top-k+expand 单 kernel
  （~0.9 ms/step）。

## 文件

| 位置 | 内容 |
|---|---|
| `vllm/models/qwen4_exp/amd/ops/qsa.py`（VM venv） | decode `partial_warps=2`，备份 `qsa.py.bak.20261207-decode` |
| `/home/magicdian/moe-tuned/E=256,N=512,device_name=AMD_Instinct_MI210.json` | `"1"` entry → BM16/BN32/BK256/G8/w2/s2，备份 `.bak.20261207-decode` |
| `patches/qsa-decode-warps.diff` | QSA 补丁 |
| `scripts/moe-tuned-E256-N512-MI210.json` | 同步后的 MoE 配置副本 |
| `scripts/bench_qwen4_decode.py` | 2K/128 decode A/B 脚本（3 次 median） |
