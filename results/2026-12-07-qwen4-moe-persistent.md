# 2026-12-07 Qwen4-35B-A3B — MoE persistent / split-K（200W，实验 #13 / 台账 #13）

## 一句话结论

在 200W + 真实路由下，两条新机制**都不采纳**：**split-K（2/4）比现 kernel 慢
2.3–3.1×**（int32 partial 的写+读 ≈1 GB/GEMM，输出面太大）；**persistent tile
调度器慢 3–15%**（固定 104 个 CTA + 串行 tile 循环，丢掉硬件块调度器的回填/延迟
隐藏）。两者都**逐位相等**（bf16 输出 maxabs 0、0 个不同元素），但 kernel 级为负。
顺带重扫 M-tile 粒度：真实路由下 **BM64/BN128 的 kernel 快 +2.6~5.4%**，
同场 200W E2E **32K +0.79% / 256K +1.30%**（上线后确认 32K +1.31% / 256K +1.46%）。
统筹按**目标指标 256K** 决定**采纳 BM64/BN128**（写入 `7392` 和 `676` entry），
服务已在 200W + 新配置运行，`/health` 200，dmesg 84 不变。

## 环境与协议

| 项 | 值 |
|---|---|
| GPU | MI210 PF，gfx90a，64GB HBM，**200W**（`Max Graphics Package Power 200 W`） |
| 服务 | 1M profile，chunk 8192，0.95，union(Triton build)+indexer(BN128)+MoE tuned+TunableOp CSV |
| 模型 | `qwen4-w8a8-exp`，E=256，topk=8；w13 GEMM `N=1024,K=2048`，w2 GEMM `N=2048,K=512` |
| 路由 | `/tmp/moe_routing_L20.pt`（真实 32K dump，M=7392） |
| 计时 | `triton.testing.do_bench(warmup=50ms, rep=300–400ms, median)`；同卡独占 |
| 硬件计数 | `rocprofv3 --kernel-trace`（LDS/VGPR/SGPR/grid/workgroup） |

每层 MoE 形状：`M=7392×4 + 2112 + 980`（88.4% token 走 7392）。
配置解析（最近邻 key）：7392→`128/256/128/G1/w8/s2`；2112→`2048` entry
`128/128/64/G8/w8`；980→`1024` entry `64/128/128/G8/w8`。

## 1. Profile / 瓶颈（200W，真实路由）

### 1.1 路由负载与 padding

L20 单 chunk：59,136 assignment，**151/256** expert 非零，median 2 / p90 477 /
max 5,724（最强 expert 占 9.7%）。按 BM 对齐后的 padding：

| BLOCK_M | padded rows | padding | w13 blocks | w2 blocks | w13 waves@104 CU | tail |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 60,496 | 2.3% | 15,124 | 7,562 | 145.4 | 0.4% |
| 32 | 62,112 | 5.0% | 7,764 | 3,882 | 74.7 | 0.5% |
| **64** | 65,600 | **10.9%** | 4,100 | 2,050 | 39.4 | 1.4% |
| **128（生产）** | 73,472 | **24.2%** | 2,296 | 1,148 | 22.1 | 4.0% |
| 256 | 90,624 | 53.2% | 1,416 | 708 | 13.6 | 2.7% |

→ **padding 是最大的一项浪费**（BM128 下每 4 个 tile 有 1 个是纯 padding 行），
而 wave 量化损失只有 4%（w13）/1.8%（w2），**长尾不是主要矛盾**。

### 1.2 kernel 时间与吞吐（M=7392，整条 `fused_experts_impl`）

| 组成 | ms/次 |
|---|---:|
| **合计** | **6.075** |
| `fused_moe_kernel` ×2（w13/w2） | 5.252 |
| `moe_sum` | 0.48（两次统计口径） |
| `silu_and_mul` | 0.192 |
| `_per_token_quant_int8` ×2 | 0.152 |
| `moe_align_block_size` | 0.11 |

- useful 372.1 GFLOP → **61.2 TFLOPS**；按 BM128 的 padded 462.2 GFLOP →
  **76.0 TFLOPS**（MI210 int8 峰值 181 TOPS → 42%）。
- 单层 MoE = 4×6.075 + 2.534(M=2112) + 1.135(M=980) = **27.97 ms**；
  ×40 层 = **1.119 s ≈ 25.0%** 的 32K 热 TTFT（4.47 s）。与旧 profile 的
  22.3%（160W）同量级。

### 1.3 occupancy / pipeline（rocprofv3）

| kernel | grid blocks（live） | waves@104 | LDS | VGPR | threads/CTA | CTA/CU |
|---|---:|---:|---:|---:|---:|---:|
| w13 (BM128/BN256) | 2,864（2,296） | 22.1 | **0** | 84 | 512（w8） | 1 |
| w2 (BM128/BN256) | 5,728（4,592） | 55.2 | **0** | 88 | 512 | 1 |
| w13 (BM64/BN128) | 9,408（8,200） | 78.8 | 0 | 92 | 512 | 1 |
| w2 (BM64/BN128) | 18,816（16,400） | 157.7 | 0 | 92 | 512 | 1 |

- **LDS = 0**：int8 dot 没有走 shared-memory staging，K 循环的 global load 直接进
  寄存器（`num_stages=2` 实际没建 LDS 双缓冲）；每 CU 只有 1 个 CTA（84–92 VGPR
  × 512 线程 ≈ 47–48K VGPR），**延迟隐藏完全依赖单 CTA 内的指令级流水**。
- 因此瓶颈是 **单 CTA MFMA 流水 + 24% padding**，不是负载不均或 tile 调度；
  22–55 个 wave 意味着块级并行度充足，split-K/persistent 没有可回收的尾部。

## 2. 候选实现

原型在 `patches/moe_persistent_splitk.py`（独立模块，**未接入服务**），
launcher 复刻 vLLM 的 int8 per-channel / dynamic per-token / silu 全链路，
可直接与 `fused_experts_impl` 对比。

### 2.1 persistent tile scheduler

与 `fused_moe_kernel` 数学完全相同的 tile 函数，网格改为固定 `P`
（104×CTAs/CU），循环 `tile = pid + it*P` 按原 group 顺序取 tile。

| 配置 | 生产 kernel | persistent | 变化 | 正确性 |
|---|---:|---:|---:|---|
| BM128/BN256，ctas=1 | 6.076 ms | 6.262 ms | **−3.1%** | bit-equal |
| BM128/BN256，ctas=2 | 6.076 ms | 6.310 ms | −3.9% | bit-equal |
| BM128/BN256，ctas=4 | 6.076 ms | 6.317 ms | −4.0% | bit-equal |
| BM64/BN128，ctas=1 | 5.920 ms | 6.812 ms | **−15.1%** | bit-equal |
| BM64/BN128，ctas=2/4 | 5.920 ms | 6.89/6.92 ms | −16~17% | bit-equal |

原因：块工作完全均匀（mask 不影响计算量），硬件调度器本来就能把几千个块填满；
persistent 把并发 CTA 从“按需回填”降到固定 104 个，串行循环又增加了
每 tile 的指针/索引重算，反而更差。BM64 的块更多（w13 9,408 块），损失被放大。

### 2.2 split-K（2/4，int32 partial + 归约）

grid `(num_tiles, SPLIT_K)`，每个 split 只跑 `K/SPLIT_K` 段，写 int32 partial；
归约 kernel 把 SPLIT 个 int32 相加后再做 `*a_scale*b_scale`（w2 再乘 router weight）
→ bf16，写回原 gather 布局。

| 配置 | 生产 kernel | splitK | 变化 | 正确性 |
|---|---:|---:|---:|---|
| BM64/BN128，SPLIT=2 | 5.920 ms | **13.73 ms** | **−132%** | bit-equal |
| BM64/BN128，SPLIT=4 | 5.920 ms | **18.62 ms** | **−215%** | bit-equal |
| BM128/BN256，SPLIT=2 | 6.076 ms | **14.91 ms** | **−146%** | bit-equal |

死因是**输出面太大**：w13 的 int32 partial = padded_rows×N×4B = 269 MB/split，
SPLIT=2 时写 538 MB + 读 538 MB + 落 bf16 134 MB ≈ 1.2 GB/GEMM ≈ 0.75 ms
（≥13% 的 kernel），再加上 split 的重复 epilogue/launch；而本题 `M_pad×N`
（67M 元素）远大于 `K=2048`，不是 split-K 适用的 skinny GEMM。
另外生产侧要动态 grid（`num_tokens_post_padded` 在 device 上），host 端无法
不 sync 地分配 partial，工程上也不可取。

## 3. 正确性

| 项 | 结果 |
|---|---|
| persistent vs 生产 `fused_experts_impl` | **bit-equal**，15,138,816 元素 0 diff，maxabs 0 |
| split-K 2/4 vs 生产 | **bit-equal**，0 diff，maxabs 0 |

关于“int32 累加是精确的”：**生产 kernel 其实不是纯 int32 累加**——
`accumulator` 初始化为 fp32，每步 `accumulator += tl.dot(a,b)`（int32→fp32）。
BK=128 的单步上界 2.06e6，典型值（零均值）只有 ~1e5，16 步内始终 <2^24，
所以 fp32 表示是精确的；split-K 的 int32 归约也在 <2^24 范围内，因此
结果与生产**逐位相同**。若换成非零均值/极端权重使累计和超过 2^24，二者会差
≤1 fp32 ulp（bf16 下通常仍为 0 diff）——这一点是理论边界，不是本次实测。

## 4. 同场 E2E A/B（200W）

旧 = 生产（7392→BM128/BN256）；新 = `/home/magicdian/moe-tuned-ab-new`
（**仅** 7392 entry 改 BM64/BN128/G1/w8/s2，其余 key 与生产完全一致）。
A1 = 实验前已在跑的生产服务；A2 = 为排除漂移，把生产配置**再重启一次**后复测。
每臂 32K 输出 32 token（记 prefill tok/s 与起始 HBM 温度），256K 输出 16 token，
每次 256K 前等 memory ≤85°C。

### 32K 热 prefill

| run | 旧 A1 | 旧 A2 | 新 |
|---|---:|---:|---:|
| 1（含冷启动） | 7311.1 (62°C) | 6999.7 (61°C) | 7082.9 (61°C) |
| 2 | 7302.4 (64°C) | 7269.9 (63°C) | 7362.2 (64°C) |
| 3 | 7299.4 (65°C) | 7313.9 (65°C) | 7358.6 (65°C) |
| 4 | 7283.3 (67°C) | 7301.3 (66°C) | 7346.0 (65°C) |
| **hot median** | **7300.9** | **7301.3** | **7358.6** |

→ 新旧差 **+0.79%**（A2 对照）/ +0.79%（A1 对照）。A1≈A2 证明无小时级漂移。

### 256K prefill

| arm | runs | median |
|---|---|---:|
| 旧 A1 | 6866.5 / 6882.7 | 6874.6 |
| 旧 A2 | 6842.9 / 6878.6 | 6860.8 |
| 新 | 6940.0 / 6950.3 / 6957.7 | **6950.3** |

→ **+1.10%（vs A1）/ +1.30%（vs A2）**，三次新样本全部高于旧样本。

### 判定

- 32K **+0.79%**；256K **+1.10%（vs A1）/ +1.30%（vs A2）**，三次新样本全部
  高于旧样本。
- 初判按“32K 最稳”视为 <1% 不采纳；统筹按**目标指标 256K + 逐位相等**
  决定采纳（见 §9）。32K 的偏低判为短上下文稀释，不是回归（上线后 32K 实测
  +1.31%，支持这一判断）。
- 与实验 #3b（160W：32K +0.14% / 256K −1.1%）相比，200W 下这个 tile 明确转为
  正收益。

## 5. 结论 / 风险 / 回退

**结论：persistent 与 split-K 均判负（kernel −3~−215%），不上线；M-tile 粒度
BM64/BN128 按目标指标 256K 采纳上线**（详见 §9）。台账记 +1.30% @256K，“连续
<1%”计数清零。

风险 / 注意：

1. 路由 dump 来自重复 SR-IOV 文本（偏斜被放大）；自然文本下 padding 更小，
   BM64 的收益会变窄。
2. rocprofv3 的单次 dispatch 时长与 `do_bench` 有 ~15% 口径差（profiler/时钟），
   本文的吞吐数字以 `do_bench` 为准，硬件计数只用于 occupancy 结论。
3. persistent 原型只覆盖 int8 per-channel、无 bias、无 EP、非 TD 路径；
   对 FP8/block-wise 未验证（本实验不需要）。
4. 生产服务未做任何代码/配置改动；原型和基准脚本只落在仓库与
   `/home/magicdian/`，服务重启不会加载。

## 6. 服务状态

- 生产配置（`VLLM_TUNED_CONFIG_FOLDER=/home/magicdian/moe-tuned`，BM128/BN256），
  1M / chunk 8192 / 0.95，**200W 不变**。
- `/health` 200；`GPU KV cache size: 1,137,527`；
  1 个 APIServer + 1 个 EngineCore。
- `dmesg` amdgpu fault/reset/error 计数 **84（实验前后一致，无新增）**。
- GPU 锁 `/tmp/qwen4-gpu.lock` 已释放。

## 7. 文件改动

**仓库（homelab-cdna2）**

- `patches/moe_persistent_splitk.py`：persistent / split-K / 归约三个 Triton
  kernel + 复刻生产 prep 的 launcher（实验用，未接入）。
- `scripts/bench_moe_int8_persistent_splitk.py`：prototype vs 生产的 kernel
  计时 + 逐位校验。
- `scripts/prof_moe_real_routing_200w.py`：padding/wave 模型、整链计时、
  torch profiler 分解。
- `scripts/bench_moe_int8_real_routing_200w_sweep.py`：BM16–128 × BN64–256 ×
  BK64/128 × G/w/s 的 144 组真实路由扫描。
- `scripts/bench_moe_int8_tail_shapes.py`：M=7392/2112/980 的 tail 形状计时。

**VM**

- `/home/magicdian/moe_persistent_splitk.py`、`bench13.py`、`moe_profile13.py`、
  `moe_sweep13.py`、`moe_tail13.py`、`moe_once13(_64).py`（草稿，可删）。
- `/tmp/prof13*_kernel_trace.csv`（rocprofv3 原始计数）。
- **未改** production JSON、TunableOp CSV/env、union/indexer、venv site-packages；
  未提交 git。

## 8. 复现

```bash
# 停服务、拿锁
mkdir /tmp/qwen4-gpu.lock
# kernel 计时 + 逐位（真实路由）
~/vllm033/bin/python ~/bench13.py
# padding/wave + 分解
~/vllm033/bin/python ~/moe_profile13.py
# 144 组真实路由 tile 扫描
~/vllm033/bin/python ~/moe_sweep13.py
# 硬件计数
rocprofv3 --kernel-trace -f csv -o /tmp/prof13 -- ~/vllm033/bin/python ~/moe_once13.py
# E2E：新臂用 VLLM_TUNED_CONFIG_FOLDER=/home/magicdian/moe-tuned-ab-new
```

## 9. 采纳决定与最终数字（统筹：按目标指标 256K）

**决定：采纳 BM64/BN128**（256K +1.30%、kernel/输出逐位相等；32K +0.79% 视为
短上下文稀释，不是回归）。

### 9.1 JSON 改动

文件 `/home/magicdian/moe-tuned/E=256,N=512,device_name=AMD_Instinct_MI210.json`
（备份 `*.json.bak.20261207-moe13`），**只改两个 entry，其余 21 个 key 全保留**：

| entry | 旧 | 新 |
|---|---|---|
| `"7392"` | `BM128 / BN256 / BK128 / G1 / w8 / s2 / nd16 / kp2` | `BM64 / BN128 / BK128 / G1 / w8 / s2 / nd16 / kp2` |
| `"676"` | `BM32 / BN128 / BK128 / G1 / w4 / s2 / nd16 / kp2` | `BM64 / BN128 / BK128 / G1 / w8 / s2 / nd16 / kp2` |

- decode `"1"` 与 `2112→2048`、`980→1024` 等 key 未动；仓库副本
  `scripts/moe-tuned-E256-N512-MI210.json` 已同步（md5 `5ea5a97e`）。
- 注意：`676` 按指示统一成 BM64，但实测 **M=676 kernel −5.8%**
  （0.8686→0.9190 ms；BM32 更优）。该 shape 不出现在 32K/256K 基准中，
  E2E 无影响；若要回退只改这一条 key。

### 9.2 上线前 bit-equal（同一组真实输入，生产路径）

| M | 旧配置 | 新配置 | bit_equal | ndiff | maxabs | kernel |
|---|---|---|---|---:|---:|---:|
| 7392 | BM128/BN256/w8 | BM64/BN128/w8 | **True** | 0 | 0 | 6.087→5.924 ms（+2.7%） |
| 676 | BM32/BN128/w4 | BM64/BN128/w8 | **True** | 0 | 0 | 0.869→0.919 ms（−5.8%） |

### 9.3 上线后确认（200W，新配置服务）

| 场景 | 旧（A2，同场重启） | 新（上线后） | 变化 |
|---|---:|---:|---:|
| 32K 热（runs 2–4 median） | 7,301.3（63–66°C） | **7,397.3**（62–65°C） | **+1.31%** |
| 256K（3 runs median） | 6,860.8（62–66°C 起） | **6,960.8**（61–65°C 起） | **+1.46%** |

- 32K 原始：7,191.5 / 7,414.8 / 7,397.3 / 7,387.3（run1 冷启动）；
  256K 原始：6,940.2 / 6,960.8 / 6,961.7（TTFT 37.22–37.33 s）。
- decode 80.9–81.2 tok/s（旧 80.3–80.6），无退化。
- 服务：200W、`/health` 200、`GPU KV cache size 1,137,527`、
  dmesg fault 计数 **84（无新增）**、GPU 锁已释放。
