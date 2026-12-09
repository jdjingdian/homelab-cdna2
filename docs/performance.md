# 性能

本文记录 Qwen4-35B-A3B 在单张 AMD Instinct MI210（`gfx90a`, 64 GiB HBM2e）上从 **2026-12-06 初始点亮**到 **2026-12-09 SGLang `main` 分叉 + 四支柱质量/吞吐 A/B 验收** 的完整性能演进记录（涵盖单流、多并发、256K、完整 1M 与 160W–300W 全功耗档位）。

## 演进总账（2026-12-06 → 2026-12-09，200W 主口径）

| 阶段 / 里程碑 | 推理栈与变体 | 32K Prefill | 256K Prefill | 1M Prefill | 单流 Decode | 并发 Decode | 原生 BF16 KV |
|---|---|---:|---:|---:|---:|---:|---:|
| Day-0 回退对照 | llama.cpp Q6 + MTP (160W) | — | 841 | 1,505 *(无 MTP)* | 39.6 *(256K)* | — | — |
| 12-06 基线 (vLLM 0.33) | W8A8 eager → 256K CUDA Graph | 4,128 *(离线)* | 2,542 | 1,218 *(慢路径)* | 8.6 → 83.5 | — | 1,046,543 |
| 12-06 11:40 Indexer 修复 | vLLM 1M 档 `num_columns` 修复 | 5,837 | 3,776 | 1,734 | 80–86 | — | 1,139,620 |
| 12-07 Indexer GEMM + 25 轮收尾 | vLLM + Union + TunableOp + MoE + HC | 7,489 | **7,015** | 4,025 | 84.0 *(160W MTP `96.45`)* | — | 1,068,380 *(MTP)* |
| 12-08 SGLang Gate 1 基线 | SGLang ROCm 10.2 `0001..0002` | — | 4,637 | — | 35.03 | — | ~1.0M |
| 12-08 SGLang Phase 1 R6 | `0003..0008`（6 轮算子优化） | **7,818** | **6,911–7,026** | **5,299** | 86.9 *(4K)* / 76.9–81.0 *(256K)* | `4K c=5`: 223.1 | 1,122,752 *(1M 档)* |
| 12-08 SGLang Phase 2 轨道 A | W8A8 + 零排序 Mega MoE INT8 (`0009..0010`) | 7,818 | **6,956** | ~5,300 | **105.5** *(4K)* / **91.7–96.5** *(256K)* | `4K c=5`: **238.3** | ~1.12M *(非投机)* |
| 12-08 SGLang Phase 2 轨道 B | Mixed `MoE4-Dense8` 非投机 (`0011`) | — | 6,505 | ~5,170 | **119.6** *(4K)* / **103.9–106.6** *(256K)* | `4K c=5`: 202.7 | **1,668,608** (@0.85) |
| 12-08 SGLang Phase 2 轨道 C | `gfx90a` DFlash2 `block_size=8` (`0012`) | 7,818 | **6,991** (W8A8) | **5,169** (MoE4) | 数学 **196–212** / 代码 **136.5** / 结构化 **250–318** / 1M **94.8** | — | **1,188,992** (MoE4 1M) |
| **12-09 `main` Fork + A/B 实测** | **`jdjingdian/sglang@mi210-gfx90a`** (`0013..0014`, `max_req=4`) | **7,818** | **6,991** (W8A8) | — | OpenCode `bs=1`: **W8A8 131.7 (160W)** vs MoE4 107.5 (200W) | EvalScope `bs=4`: **W8A8 295.6 (峰 428, 160W)** vs MoE4 112.4 (200W) | **W8A8 `751,616`** / MoE4 **`1,403,648`** (@0.89) |

---

## 第一部分：vLLM 0.33（ROCm 7.2.4）历史演进（2026-12-06 — 12-07）

### 测试环境（vLLM 阶段）

| 项 | 值 |
|---|---|
| GPU | MI210，`gfx90a`，64GB HBM，200W |
| 主机 | Ubuntu 24.04，24 vCPU，62GB 可用 RAM |
| 运行时 | vLLM 0.33.0rc1.dev229+rocm72，torch 2.13.0+git733fca1；系统 ROCm 7.2.4（`rocprofiler-sdk` / `rocprof-compute` / `hsa-amd-aqlprofile` 已安装） |
| 模型 | `local-Qwen4-35B-A3B-W8A8-INT8`（int8 experts，FP8 PLE，BF16 其余） |
| 服务参数 | `--max-model-len 262144 --max-num-seqs 1 --gpu-memory-utilization 0.92`，cudagraph，`--language-model-only` |
| 客户端 | 同一台 VM，本地 HTTP，stream=true |
| 输入 | 约 259K token 的重复文本，prompt token 数由同一 tokenizer 统计 |
| 输出 | 16 token，`ignore_eos=true` |

`--max-num-seqs 1` 是 256K 基线的一部分，用来限制每个序列的 GDN/mamba state 显存。多并发需要另测。

## 256K 结果

| 场景 | TTFT | prefill | decode | 说明 |
|---|---:|---:|---:|---|
| 冷启动 | 108.3 s | 2,393 tok/s | 73.8 tok/s | 首次 259K 请求，QSA/fused_moe 有 Triton JIT |
| 热请求 | 101.9 s | 2,542 tok/s | 83.5 tok/s | 不同 nonce，JIT 已完成 |
| 前缀缓存命中 | 0.81 s | — | 87.7 tok/s | 相同 prompt，KV 直接复用 |

冷启动到热请求的差约 6%，来自 Triton JIT 编译。日志里能看到两条：

```text
Triton kernel JIT compilation during inference: _qsa_sparse_paged_gqa_splitk_kernel
Triton kernel JIT compilation during inference: fused_moe_kernel
```

前缀缓存命中时 TTFT 0.81 s，说明 vLLM 的 prefix caching 对重复的长文档有效。这个 0.81 s 不是 prefill 性能。

## max_model_len 的影响（2026-12-06 优化轮）

同一 259K token prompt、16 输出 token，单流、无 MTP：

| `--max-model-len` | `--max-num-batched-tokens` | `--gpu-memory-utilization` | KV 池 | TTFT | prefill | decode |
|---:|---:|---:|---:|---:|---:|---:|
| 262,144 | 8192 | 0.92 | 1,046,543 | 101.9s | **2,542** | 83.5 |
| 262,144 | 32768 | 0.92 | 705,147 | 87.6s | **2,957** | 79.0 |
| 1,048,576 | 8192 | 0.95 | 1,138,573 | 212.8s | **1,218** | 77.8 |

32K prompt 对照：离线 32K-max 引擎约 **4,128 tok/s**，线上 1M-max 服务稳定约
**1,300 tok/s**（冷/热/第三次都约 25s；JIT 只在首个形状）。

结论：`max_model_len=1M` 让 QSA 在短/中上下文走慢路径，256K 约 2.1×、32K 约
3.2× 的 prefill 损失。JIT 只影响首次形状；稳态差异是 max-len 的 kernel 路径。
详见 [results/2026-12-06-qwen4-w8a8-optimization.md](../results/2026-12-06-qwen4-w8a8-optimization.md)。

## QSA indexer 的 max_model_len 修复（2026-12-06 11:40）

根因不在 QSA 的稀疏 attention（它的 tile 已按 token 数选择），而在 indexer 的
打分宽度：`qsa_select_paged_tokens` 用页表容量
`page_table.shape[1] * k_cache.shape[1]`（≈`max_model_len / compress_ratio`）
作为 MQA kernel 的 grid 宽度和 logits 宽度，而每行实际只需要
`min((pos+1)//cr, seq_len//cr)` 列。1M 档下 32K prompt 也被按 262,144 列打分。

修复：`qsa_mqa_paged` 本来就有 `num_columns` 参数；AMD indexer 现在传
`num_columns = cdiv(metadata.max_seq_len, compress_ratio)`，并向上取 128 对齐、
下限为 `block_topk`。`max_seq_len` 随 chunked prefill 逐 chunk 增长，所以长
prompt 的 indexer 成本随进度增长，而不是恒定满容量。

同一 1M profile（`max-model-len 1048576` / chunk 8192 / 0.95，KV 1,139,620）：

| 场景 | 修复前 | 修复后 |
|---|---:|---:|
| 32K prefill | ~1,300 | **4,545 冷 / 5,837 热** |
| 32K decode | — | 80.8 |
| 256K prefill | 1,218 | **3,733–3,776** |
| 256K decode | 77.8 | 75–86 |
| 1M prefill | ~1,200（外推） | **1,734**（TTFT 598.9s） |
| 1M decode | — | 84.9 |

单 1M profile 的 256K prefill 已超过原 256K 吞吐档（2,542 / 2,957），双 profile
不再需要。decode 与上下文长度基本无关，瓶颈在 MoE/GDN/kernel launch。
详见 [results/2026-12-06-qwen4-qsa-indexer-fix.md](../results/2026-12-06-qwen4-qsa-indexer-fix.md)。

## prefill kernel 配置调优（2026-12-06 13:40）

在 indexer 修复之上继续调 kernel 参数。结论：QSA sparse attention 的当前配置
已是最优（`M=8,N=64,w=2,s=1`，15 组扫描中最快）；Humming MoE 不支持 ROCm；
`VLLM_ROCM_USE_AITER=1` 无变化。唯一有效的是 **MoE 的 8192-token 配置**：
内置 MI210 JSON 只到 4096，8192 chunk 会回退，导致 MoE kernel 用错 tile。
新增 `8192: M=64,N=64,K=128,GROUP_SIZE_M=1,w=4,s=2` 后，MoE 从 7.85ms
降到 6.87ms（-12.5%），端到端：

| 场景 | 调优前 | 调优后 |
|---|---:|---:|
| 32K prefill | 5,837 | **5,918–5,959** |
| 256K prefill | 3,733–3,776 | **3,786–3,832** |

生效方式是 `VLLM_TUNED_CONFIG_FOLDER=/home/magicdian/moe-tuned`，不改
site-packages；不带该环境变量重启会退回旧配置。详见
[results/2026-12-06-qwen4-prefill-kernel-tuning.md](../results/2026-12-06-qwen4-prefill-kernel-tuning.md)。

## 配置优化轮（2026-12-06）

| 改动 | prefill | decode | 备注 |
|---|---:|---:|---|
| MI210 MoE 配置（MI325 `E=256,N=512`） | 2,632 | 79.8（64 token） | 启动不再提示 default |
| `--max-num-batched-tokens 32768` | 2,957 | 79.0（64 token） | KV 1,046,543 → 705,147 |
| fp8 KV + chunk 32768 + 1M | 1,032 | 76.4 | KV 1,581,088；容量档，prefill 慢 2.9× |

fp8 KV 在 gfx90a 无 FP8 ALU，长 prefill 是软件模拟；只作为容量档。
AMD MI350 的 -1~10% 是 gfx950 原生 FP8，不能外推。

## QSA tile-union（2026-12-06）

相邻两行共享选中 block 的并集，一次遍历完成 masked online softmax，并把
每行 3 个 tail token 并入同一个 softmax。单流、1M profile、chunk 8192、0.95，
基线含上面的 MoE 8192 配置：

| 场景 | TTFT | prefill | decode | 对无 union 基线 |
|---|---:|---:|---:|---:|
| 32K 热 | 5.10s | 6,400 | 88.9 | 5,918–5,959 → **+7.4~8.1%** |
| 259K | 65.4–66.1s | 3,920–3,963 | 86.5–87.3 | 3,786–3,832 → **+2.3~4.7%** |

首次 256K 集成因 `physical_page * block_stride` 的 int32 溢出触发
`hipErrorIllegalAddress`（QSA KV 的 block stride 是 11,151,360 元素，
物理页号 ≥193 即溢出）；改成 int64 后通过。长上下文收益缩小，因为相邻行
的 block 重叠下降，并集接近单行的 2×，masked dot 的无效计算也接近 2×。
详见 [results/2026-12-06-qwen4-qsa-tile-union-prototype.md](../results/2026-12-06-qwen4-qsa-tile-union-prototype.md)。

## QSA indexer 分块 GEMM（2026-12-07）

256K 尾段 profile 显示 `_qsa_mqa_paged_kernel`（indexer）占 **49.9%**：原 kernel
一行 query、32 列一个 program，K 被每行、每个 head 重读。改成 BLOCK_M=32 行
共享一个 K tile + bf16 `tl.dot`（BLOCK_N=128, w=4），单次调用 16.2×，
top-512 与原 kernel 完全一致。

| 场景 | 基线 | 仅 union | +indexer GEMM |
|---|---:|---:|---:|
| 32K 热 | 5,918–5,959 | 6,400 | **6,906（+15.9~16.7%）** |
| 256K | 3,786–3,832 | 3,920–3,963 | **5,675–5,693（+48~50%）** |
| 1M | 1,733.8 | — | **4,024.6（+132%）** |

256K 首次越过 5K 目标，TTFT 65.4s → 45.5s；1M TTFT 598.9s → 255.5s；
decode 不变（86.9–92.1）。1M 的 late chunk 会把 indexer 行切片压到 ~130 行
（128MB logits 工作区），所以 fast-path gate 是 `rows >= 32`（低于此走原
kernel，覆盖 decode）。详见
[results/2026-12-07-qwen4-qsa-indexer-gemm.md](../results/2026-12-07-qwen4-qsa-indexer-gemm.md)。

> 2026-12-07 复核：部署的 `qsa_indexer_gemm` 默认曾是 `block_n=64`；
> 改成 **128** 后 scorer 再快 2.4–2.8×（同 BN 下 paged 与 packed 等价）。
> K 连续化本身只有 0–7%，pack 默认关闭（省 67MB buffer + 两个 kernel）。

> 注：该节的 union / union+indexer 200W 数字对应 2026-12-07 质量修复前的
> union（输出 stride bug）；修复后的数字见下面的 160W 一节。indexer 本身
> 在真实 256K 数据和端到端 greedy 上均验证无损。

### 160W 夜间档（2026-12-07）

为了降噪把 power cap 降到 160W（`sudo rocm-smi --setpoweroverdrive 160`）。
下表是**质量修复后**的数字（indexer + union；union 已修输出 stride 和前
2048 token 两个 bug）：

| 场景 | 200W（修复前，仅参考） | 160W（修复后，BN128） |
|---|---:|---:|
| 32K 热 | 6,906 | **5,590** |
| 256K | 5,693 | **4,393 median**（4.0–4.78K，HBM 热波动） |

indexer-only 的旧 BN64 值是 32K 5,191 / 256K 3,687；BN128 后未单独复测。
修复前的 200W union 数字对应**错误输出**（输出 stride bug），不能作为部署
指标；200W 修复后待复测。质量门细节（indexer 真实数据无损、union 2 ulp、
两个 bug）见
[results/2026-12-07-qwen4-quality-gate.md](../results/2026-12-07-qwen4-quality-gate.md)。

160W 下 indexer 修复后的剩余瓶颈：dense BF16 GEMM 25.3%、union 18.3%、
MoE 17.0%、indexer GEMM 15.8%、GDN 6.7%、hyperconnection 4.3%、
top-k 3.6%。后续已兑现：indexer BN128（scorer 2.4–2.8×）、MoE 专用 tile
（+1.6%）、TunableOp（+4.0~5.1%）；union 重调、chunk 12288/16384 无收益。
8K 在 160W 下仍不现实。
详见 [results/2026-12-07-qwen4-160w-profile-and-levers.md](../results/2026-12-07-qwen4-160w-profile-and-levers.md)。

## chunk 16384 / 12288（2026-12-07，160W，无收益）

1M profile（0.95）下 **chunk 16384 放不进 KV**：需 20.81 GiB，可用 20.41 GiB，
估算最大长度 **1,027,488**（<1,048,576）。退到 12288：KV **1,088,342**，1M 可用，
但同场 A/B 32K 热 **5,566 → 5,513**（−0.9%）、256K 稳态 4,787–4,825 → 4,832（+0.3%），
**<1% 且主判据为负，已回退 8192**。原因：160W 功耗墙下 chunk 12288 升温更快
（32K 三次 85°C vs 82–84°C），sustained 吞吐被热节流吃掉。

副产物：MoE 配置查找是**最近邻 key**，chunk 12288 的主批（M≈11088）原本落到
8192 entry，比 128/256 tile 慢 9.5%；新增 `16384`/`12288` 两条 key（M128/BN256/
BK128/G1/w8/s2，与 7392 同 tile，M=16384 kernel +5.9%），但端到端未兑现。
详见 [results/2026-12-07-qwen4-chunk16384.md](../results/2026-12-07-qwen4-chunk16384.md)。

## TunableOp dense GEMM（2026-12-07）

torch 默认已经走 hipBLASLt；`TORCH_BLAS_PREFER_HIPBLASLT=1` 是空操作，
强制纯 rocBLAS 反而 −1.5%。用 `PYTORCH_TUNABLEOP_ENABLED=1` + 预生成 CSV +
`TUNING=0` 逐 shape 选库，160W 同场温度对齐：32K **+4.0%**、256K **+5.1%**
（4,835–4,840 → **5,084**）。

- CSV 有 torch/ROCm/hipBLASLt/gfx90a 版本锁；升级后自动回落 baseline，需重调。
- 生产绝不能开 `TUNING=1`（首请求 813s，换 prompt 长度再 +128s）。
- 数值等价（fp32 maxabs 0.5，约 1 bf16 ulp），4K/32K greedy smoke 与
  baseline 逐字一致。
- CSV 副本：`scripts/tunableop-MI210-gfx90a-rocm7.2.4.csv`。

## union build 内核化（2026-12-07）

`_build_union` 从 torch 多算子（sort/diff/cumsum/scatter）换成单 launch
Triton（`tl.sort` + key 编码），`u4/mt/lengths` 与 torch 版**逐字节相等**；
build 2.345→**0.275ms**（8.5×，nt=3696）。160W 同场：32K **+2.15%**、
256K **+2.66%**（5,158→5,295）；最终 32K 复测 **6,040–6,082**。
`VLLM_QSA_UNION_BUILD=1`（代码默认 0，启动脚本开）。首次请求多一次 Triton
JIT；block<2^18（1M）且 cap 为 2 的幂，超出自动回落 torch。

## 200W 白天档（2026-12-07）

power cap 200W；全量配置（Triton union build + BN128 + MoE tuned +
TunableOp CSV）：

| 场景 | 200W |
|---|---:|
| 32K 冷 | 7,089 |
| 32K 热 | **7,397**（MoE BM64 后；A/B +1.31%） |
| 256K median | **6,961**（6,940 / 6,961 / 6,962；TTFT 37.2–37.3s；A/B +1.46%） |

MoE 的 7392 entry 从 `BM128/BN256` 改为 **`BM64/BN128`**（真实路由扫描，
fused_moe 输出逐位相等），按 256K 目标指标采纳；676 entry 后续改为
**`BM32/BN128/w4`**（该 tail shape 快 8.8%，E2E ≈0.1%）。decode 81–91
（8-token 短序列噪声）；
与 160W 全量（5,981 / 5,295）相比约 +24% / +31%。

**hc-fast + actquant 打包（2026-12-07）**：`QWEN4_HC_FAST=1` +
`VLLM_QWEN4_FUSED_MOE_ACTQUANT=1`（combine / actquant 逐位相等，gate_mix
604/15M 元素 ≤1 ulp）。同场 200W：32K **+1.59%**（7,371→7,489）、
256K **+1.40%**（6,918→**7,015**），TTFT 37.0s；已设为启动脚本默认。
单独项都 <1%，打包后过线，说明小项可以叠加。
TunableOp CSV 是 160W 下调的，200W 重调是后续候选。详见
[results/2026-12-07-qwen4-200w-baseline.md](../results/2026-12-07-qwen4-200w-baseline.md)。

## Decode 200W（2026-12-07）

2K prompt / 128 output / greedy，`(completion-1)/(total-ttft)`，3-run median：

| 配置 | decode |
|---|---:|
| 改前 | 81.33 tok/s |
| 改后（QSA sparse `partial_warps 4→2` + MoE `M=1` tile `BM16/BN32/BK256/G8/w2`） | **84.00 tok/s（+3.28%）** |

两项均逐位相等；32K prefill 无回退（7,396），32K decode 84.5。
Profile 瓶颈：bf16 skinny GEMV **42%**、MoE 25%、QSA 10%、HC 11%、GDN 7.6%；
1 行 kernel 的延迟/固定开销为主（权重 roofline ~2ms vs 实际 ~11.9ms/step）。
**无 MTP 下 150 tok/s 不可达，需要 MTP/DFlash2。**

160W 夜间：严格 1 ulp 下 Triton GEMV 只剩 3 个小 shape，A/B **+0.39%**
→ 不采纳；HC decode 无更快变体；160W decode **~80 tok/s**。

投机路线（2026-12-07 评估）：
- **DFlash2 不可接**：vLLM 0.33 只有 Qwen3 的 `DFlash2DraftModel`；Qwen4 无
  target hidden-state taps；draft 是独立 checkpoint；SGLang 0.5.x 无 Qwen4。
- **MTP 可行**：vLLM 0.33 已注册 `Qwen4ExpMTP`，checkpoint 含 `mtp.*` 权重；
  上次失败点是 `index_share_for_mtp_iteration` + `draft_lm_head_quantization=fp8`。
- **carryover**：prefill 100%；decode 通用（TunableOp 需补 M=D+1、HC/actquant/
  PLE/布局）可用；**M=1 专用全部失效**（Triton GEMV、MoE `"1"` tile、QSA
  1-row、indexer 1-row/top-k），需按 verify 的 M=D+1 重调。

## MTP N=1（2026-12-07，160W）

```bash
--speculative-config '{"method":"mtp","num_speculative_tokens":1}'
--max-model-len 1048576 --gpu-memory-utilization 0.985   # KV 1,068,380（1.02×）
# 0.95 util 下 MTP 只能 917,504（KV 964,315）
```

| 指标 | 非投机 | MTP N=1 |
|---|---:|---:|
| decode（2K/128 greedy） | 80.14 | **95.07（+18.6%）** |
| + M=2 MoE tile | — | **96.45（+20.4%）** |
| accept rate（自然 prompt） | — | **82.9%** |
| 32K prefill | 6,094 | 5,814（**−4.6%**） |

- 无损：固定 prompt greedy 64 token 与非投机逐 token 相同；仅在一个完全平局
  （margin=0）处可翻转，属 near-tie。
- N=2 / N=3 更差（64.57 / 76.85），只上 N=1。
- M=2 verify：MoE `"2"` `BM16/BN32/BK256/G8/w2/s2/kp2`（74.41→64.12µs，
  bit-equal，1.16×）；QSA/indexer M=2 无有效收益；TunableOp M=2 不适用
  （M≤5 走 wvSplitK）。
- util：0.95→917K；**0.985→1M（KV 1,068,380，0 OOM）**；0.99→1M
  （KV 1,082,972，首请求一次可恢复 OOM）；0.98 外推 <1M。
- 旧失败根因是 `draft_lm_head_quantization=fp8`（gfx90a 无 FP8 ScaledMM），
  去掉即可；`index_share_for_mtp_iteration` 不设。
- **代价**：32K prefill **−4.6%**（draft 对整块 prefill token 跑一遍，固有
  开销；draft 有自己的 QSA KV，不能安全跳过前序 token）。

## 短上下文

8K 上下文的 64 token 请求在 1.6 s 内完成，端到端约 40 tok/s。这个数字包含 prefill 和首个 decode 的调度开销，不是纯 decode 吞吐。

`--enforce-eager` 下同一模型约 8.6 tok/s；cudagraph 把 decode 拉到约 40–80 tok/s 区间。cudagraph 的启动代价是 torch.compile + capture，约 5–7 分钟。

## 显存和 KV

启动日志：

```text
Model loading took 36.41 GiB memory
GPU KV cache size: 1,046,543 tokens
Maximum concurrency for 262,144 tokens per request: 3.99x
```

| 项 | 值 |
|---|---:|
| GPU 权重 | 约 36.4GiB |
| KV 池 | 21.4GiB |
| 峰值激活 | 约 1.2GiB |
| CUDA graph | 约 0.2GiB |
| HBM 合计 | 约 59GiB / 64GiB |
| host PLE | 20.5GB pinned |

1M 窗口需要约 4 倍 KV。0.92 利用率下是 1,046,543 token，比 1,048,576 少 2,033 个；
把 `--gpu-memory-utilization` 提到 0.95 后，1M 档实测 KV **1,138,573 tokens**
（1.09×），完整 1M 容量可用。修复 indexer 的 max-len 依赖后，1M 档的 256K
prefill 从 1,218 回到 **3.73–3.78K**（见上面的修复一节），不再需要单独的
256K profile。完整 1M 请求的验收见
[results/2026-12-06-qwen4-qsa-indexer-fix.md](../results/2026-12-06-qwen4-qsa-indexer-fix.md)。

## 与其他路径的对比

| 路径 | 上下文 | prefill | decode | 条件 |
|---|---:|---:|---:|---|
| vLLM W8A8（本仓库） | 256K | 2,393 / 2,542 | 73.8 / 83.5 | MI210，200W，单流，16 token 输出，256K-max |
| vLLM W8A8（本仓库，1M 档，indexer 修复后） | 256K | **3.73–3.78K** | 75–86 | MI210，200W，单流，16 token 输出，`max-model-len 1048576` |
| llama.cpp Q6 + MTP | 256K | 841 | 39.6 | CT210 VF，160W，不同二进制 |
| llama.cpp Q6 + MTP | 128K | 1,025 | 42.1 | CT210 VF，160W |
| llama.cpp Q6（无 MTP） | 1M | 1,505 | 21.7 | CT210 VF，160W，text-only |
| llama.cpp Q6 + MTP | 9K | 3,008 | 90.7 | CT210 VF，250W |
| vLLM W8A8（Qwen3.8-27B） | 4K | — | 22–28 | MI210，200W，不同模型 |

这些数字的条件不同，不能直接说某条路径在所有场景都更快。能确认的是：

- 在 256K 长上下文，vLLM W8A8 的 prefill 和 decode 都高于 llama.cpp Q6 在同一硬件代际上的记录；
- 在 9K 短上下文，llama.cpp Q6 + MTP 的 decode 更高；
- 1M 只有 llama.cpp 的无 MTP 记录，vLLM 还没有验收。

完整的 llama.cpp 数据来自旧环境和不同的电源设置，仅作参考。Qwen3.8-27B 是 dense/GDN hybrid，不是 Qwen4 MoE，不能外推。

## 复现命令

```bash
~/vllm033/bin/python scripts/bench_openai_longctx.py \
  --base-url http://127.0.0.1:8000 \
  --model Qwen4-35B-A3B \
  --tokenizer "$HOME/qwen4-w8a8-exp" \
  --prompt-tokens 260000 \
  --max-tokens 16 \
  --nonce "$(date +%s)"
```

脚本输出 JSON，包含 `prompt_tokens`、`ttft_s`、`prefill_tok_s`、`decode_tok_s`。本页结果里的 `decode_tok_s` 按 `completion_tokens / (total_s - ttft_s)` 计算；脚本同时打印 `decode_after_first_tok_s`，按 `(completion_tokens - 1) / (total_s - ttft_s)` 计算。两个口径都只覆盖 16 个输出 token。同一 prompt 再跑一次会命中前缀缓存，TTFT 会降到 1 秒以内；要测真实 prefill，必须换 nonce。

## 测量边界

- decode 只统计 16 个输出 token，样本短，不能当作稳定吞吐。
- 单请求，`--max-num-seqs 1`；多并发未测。
- 功耗墙 200W，但没有逐次记录功耗和温度。
- Triton JIT 会让首次请求变慢；热请求才是稳定值。
- 256K 的 prompt 是重复文本，不是自然文档；真实文档的 token 分布和 attention 行为可能不同。
- 前缀缓存开启，重复请求的 TTFT 不代表 prefill 能力。

下一步的测量计划见 [roadmap.md](roadmap.md)。

---

## SGLang ROCm 10.2 全栈优化（2026-12-08，200W 主口径）

在独立 venv（ROCm 10.2.0 / PyTorch 2.14.0 / Triton 3.9.0，禁用 AITER/FlyDSL）下，基于 SGLang PR `#55182` 与 `patches/sglang-rocm102/0001..0012` 完成了 Phase 1（6 轮）与 Phase 2（4 轮：Mega MoE + Mixed INT4/INT8 + `gfx90a` DFlash2 + 1M 共存），原生 BF16 KV：

| 方案（200W, MI210 ×1） | 权重显存 | 4K Decode | 32K Decode | 256K Prefill / Decode | 1M Prefill / Decode | 4K `c=5` 聚合 | 正确性 |
|---|---:|---:|---:|---:|---:|---:|:---:|
| SGLang Gate 1 基线 | 36.54 GiB | ~38 | 35.7 | `4,637` / `35.03` | — | — | 10/10 |
| SGLang Phase 1 R6（W8A8 非投机） | 36.54 GiB | 86.94 | 85.84 | `6,911.1` / `76.88` (R1 `80.98`) | `5,299.2` / `70.02` (`62.76 GiB`) | 223.08 | 10/10 |
| **Phase 2 轨道 A（W8A8 + Mega MoE INT8）** | 36.54 GiB | **`105.48`** | **`104.50`** | **`6,955.6`** / **`91.65`** (R1 **`96.50`**) | 支持 (~1.12M KV) | **`238.34`** (`153.5W`) | **10/10** |
| **Phase 2 轨道 B（Mixed `MoE4-Dense8` 非投机）** | **`20.81 GiB`** | **`119.59`** | **`118.15`** | `6,505.4` / **`103.93`** (R1 **`106.59`**) | 原生 `1.67M` KV (@0.85) | `202.71` (`179.1W`) | **10/10** |
| **Phase 2 轨道 C-1（W8A8 + DFlash2, 256K）** | `36.74+1.25 GiB` | **`281.88`** (R1 `318.0`)\* | — | **`6,991.1`** / **`267.49`**\* | OOM | — | PASS |
| **Phase 2 轨道 C-2（Mixed + DFlash2, 256K/1M）** | **`20.81+1.25 GiB`** | **`217.92`**\* | **`276.38`**\* | `6,564.0` / **`250.13`**\* | **`5,168.5` / `94.80`** (`60.44 GiB`) | — | **10/10 + 1M NIAH** |

> \*`bench_harness` 为合成长上下文（`AL=5.4–7.95`）；真实无重复提示词下（200W, `cuda graph: True`）：Mixed+DFlash2 数学 **`195.95 tok/s`**（decode `203.63`, AL 6.35）、Python 代码 **`136.47 tok/s`**（AL 4.33）、英文散文 **`116.63 tok/s`**（decode `128.40`, AL 3.38）、低可预测中文事实 `50.22 tok/s`（AL 1.82）；W8A8+DFlash2 数学 **`212.42 tok/s`**（AL 5.05）。

### 全功耗散热曲线（160W–300W，满速风扇实测，W8A8 R6）

| 功耗上限 | 32K Prefill | 256K Prefill | 256K Decode | 峰值 Junc / HBM (°C) | 散热评估 |
|---:|---:|---:|---:|---:|---|
| 160 W | 6,518.1 | 5,741.9 (`36.61 tok/J`) | **80.73** | ≤76 / 宽松 | 静音长稳，Decode 零损失 |
| **200 W（推荐）** | 7,817.6 | 6,911.1 (R1 `7,025.5`) | 76.88–80.98 | 81 / 充裕 | **长期甜蜜点** |
| 250 W | 9,130.6 | 8,116.2 | 79.00 | 83 / **87** | 满扇短时可用，长稳偏紧 |
| 300 W | **9,866.0** | **8,770.2** | 76.33 | 90 / **92 ⚠️** | 满扇 40s HBM 触 92°C 保护中止 |

完整细项见 [2026-12-08 Phase 1 & 散热留档](../results/2026-12-08-qwen4-sglang-rocm102-phase1-and-power.md)、[2026-12-08 Phase 2 报告](../results/2026-12-08-qwen4-sglang-megamoe-mixed-dflash2.md) 与 [KV 量化 ROI 报告](../results/2026-12-08-qwen4-kv-quant-roi.md)。

---

## SGLang `main` 分叉 + KV 扩容 + DFlash2 真实并发 A/B 实测（2026-12-09）

将全部 12 个补丁迁移至上游 SGLang `main`（[`jdjingdian/sglang@mi210-gfx90a`](https://github.com/jdjingdian/sglang/tree/mi210-gfx90a) `c79830bfaa`，补丁 `0001..0014`）并收紧 `--max-running-requests 4 --cuda-graph-max-bs-decode 4 --mem-fraction-static 0.89`（DFlash2 模式下省出 `2.40 GiB` `intermediate_ssm_state_cache`）：

- **显存与 KV 容量**：
  - `W8A8-INT8 + DFlash2`：权重 `36.54 + 1.25 GiB`，原生 BF16 KV 从 `463,168` 增至 **`751,616` tokens（+62%）**，剩余显存 `6.14 GiB`；
  - `MoE4-Dense8 + DFlash2`：权重 `20.81 + 1.25 GiB`，原生 BF16 KV 达 **`1,403,648` tokens**，剩余显存 `5.22 GiB`。
- **4,039 个真实 Decode Batch 日志对比（OpenCode `bs=1` 与 EvalScope `bs=4`, `DFlash2 block_size=8`）**：

| 负载模式 | Model A (`W8A8-INT8`, **160W**) | Model B (`MoE4-Dense8`, **200W**) | 根因说明 |
|---|---:|---:|---|
| `bs=1`（OpenCode 实时编码） | `AL=3.72` (中位 `3.42`) · **`131.7 tok/s`** | `AL=3.35` (中位 `3.05`) · **`107.5 tok/s`** (-18.4%) | INT4 扰动拉低草稿接受率约 10%，且思考链变长 |
| `bs=4`（EvalScope `M=32` Verify） | `AL=3.51` (中位 `2.95`) · **`295.6 tok/s`**（峰值 `428`） | `AL=3.58` (中位 `3.10`) · **`112.4 tok/s`** (**慢 2.63×**) | `0011` 仅 `M <= 8` 走 SWAR `sdot4`，`M=32` 跌落每步整层全量 256 专家 INT4→INT8 反量化路径 |

- **质量 A/B 选型结论**：964 题全集标准榜与 250K RULER 两者统计无显著差异（`91.39%` vs `90.56%`, `McNemar p = 0.358`），但真实 OpenCode 编码任务 **W8A8 `8/8 (100%, 708s)` 完胜 MoE4 `6/8 (75%, 1,198s)`**，外部双盲裁判（`deepseek/deepseek-v4-pro`）裁决 **W8A8 4 : MoE4 1 : TIE 3**。详见 [2026-12-09 质量与吞吐 A/B 选型报告](../results/2026-12-09-qwen4-w8a8-vs-moe4-quality-ab.md)。
