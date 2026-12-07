# 2026-12-07 Qwen4-35B-A3B — MoE 真实路由重扫（实验 #6 / 台账 #3b）

## 一句话结论

真实路由**高度偏斜**（L20 单 chunk：median 2、p90 477、max 5,724 / 256 个 expert，
仅 151 个被激活），在这种分布下 **BM=64/BN=128/G1/w8 的 MoE kernel 比现有
BM=128/BN=256 快 +3.6%（L20），跨层 +1.4~3.1%，算子逐位相等**；但端到端
**32K 仅 +0.1~0.4%（噪声内）、256K −1.1%**，未达到 ≥1% 门限 →
**生产保留旧 entry（M128/BN256），本实验判定“无收益”**。同一配置在**均匀随机
路由下反而慢 3.6%**，直接证实实验 #3 的告诫：MoE tile 的排序依赖真实路由分布。

## 环境与协议

| 项 | 值 |
|---|---|
| GPU | MI210 PF，gfx90a，64GB HBM，**160W**（`Max Graphics Package Power 160.0`） |
| 服务 | 1M profile，chunk 8192，0.95，union+indexer（paged BN128，pack off）+ MoE tuned JSON + TunableOp CSV（TUNING=0） |
| 模型 | `qwen4-w8a8-exp`，E=256，N=512，K=2048，topk=8，40 层 MoE |
| 路由 dump | venv `routed_experts.py` 的 env-gated hook（`MOE_ROUTING_DUMP=1`），真实 32K 请求 |
| 微基准 | `scripts/bench_moe_int8_real_routing.py`（新增），与生产 `fused_experts_impl` 同一路径 |
| 时间 | 2026-12-07 01:04–01:38 UTC，全部串行，GPU 锁持有 |

## 1. 真实路由 dump

Hook 加在 `RoutedExperts.forward_modular`（modular 路径，`topk_weights`/`topk_ids`
已是最终喂给 kernel 的值），只在 `MOE_ROUTING_DUMP=1` 时生效；跳过 startup
dummy profile 的 M=8192，只记录真实请求。一次 32K 请求后保存：

- `/tmp/moe_routing_L0.pt`、`L10.pt`、`L20.pt`、`L30.pt`：整层 `hidden_states`
  (7392×2048 bf16) + `topk_weights` + `topk_ids`；
- `/tmp/moe_routing_layers.jsonl`：每层每次调用的 expert count 直方图。

**32K 请求的 MoE 形状**（每层）：`M=7392 × 4` + `M=2112 × 1` + `M=980 × 1`
（合计 32,660 token）。即 **88.4% 的 token 走 M=7392 entry**，M=7392 仍是最重要的 key。

### 路由分布（L20，单个 M=7392 chunk，59,136 个 assignment）

| 指标 | min | p25 | median | p75 | p90 | max | mean | 非零 expert |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 每 expert token 数 | 0 | 0 | **2** | 38 | **477** | **5,724** | 231.0 | **151 / 256** |

Top-10 expert（id: count）：`232:5724, 125:5184, 190:4639, 96:4537, 10:3644,
87:3091, 143:2867, 68:2410, 184:2093, 173:2007`。最强单 expert 占全部
assignment 的 **9.7%**。

跨 40 层 × 4 个满 chunk（160 次 MoE 调用、9,461,760 assignment）聚合：每
expert 计数 min 7,159 / median 34,699 / max 92,287；单层 4 次调用的 per-expert
max 约 11.5K–29.5K，层间偏斜程度有差异，但**所有层都远非均匀**。

> 说明：本实验的 32K/256K 基准 prompt 是重复的 SR-IOV 文本，路由偏斜被放大。
> 自然文本的偏斜会小一些；这直接限制了本结论的普适性（见“风险”）。

## 2. 真实路由微基准（M=7392）

同一份 L20 真实 hidden states + topk；`do_bench(rep=400ms, median)`，先 screen
（rep=120）再对前 4 名 + 旧配置做 **6 轮交替长测**。

### 长测 finalist（M=7392，真实路由）

| 配置（BK=128, nd16, kp2, s2） | median ms | vs 旧 |
|---|---:|---:|
| **BM64 / BN128 / G1 / w8** | **7.1149** | **+3.64%** |
| BM64 / BN128 / G8 / w8 | 7.1769 | +2.80% |
| BM128 / BN256 / G1 / w8（现生产） | 7.3786 | 0.00% |
| OLD_PROD（同一配置，重复测量） | 7.3840 | 0.00% |
| BM128 / BN128 / G1 / w4 | 7.4806 | −1.31% |

`BM128/BN256/G1/w8` 与 `OLD_PROD` 是同一配置，两者相差 0.07%，可视为
run-to-run 噪声底；BM64/BN128 的 +3.6% 远在其上。

### 全部 16 个候选（screen，rep=120，仅排序用）

| 配置 | ms | 配置 | ms |
|---|---:|---|---:|
| BM64/BN128/G1/w8 | 7.005 | BM64/BN256/G1/w8 | 7.595 |
| BM64/BN128/G8/w8 | 7.071 | BM64/BN128/G8/w4 | 7.611 |
| BM128/BN256/G1/w8 | 7.298 | BM64/BN256/G8/w4 | 7.613 |
| BM128/BN128/G1/w4 | 7.387 | BM64/BN256/G1/w4 | 7.622 |
| BM128/BN256/G8/w8 | 7.411 | BM128/BN256/G1/w4 | 7.627 |
| BM64/BN128/G1/w4 | 7.504 | BM64/BN256/G8/w8 | 7.642 |
| BM128/BN128/G1/w8 | 7.508 | BM128/BN128/G8/w8 | 7.680 |
| BM128/BN128/G8/w4 | 7.535 | BM128/BN256/G8/w4 | 7.701 |

结论：真实偏斜路由下 **BM=64 + BN=128 + w8** 稳定领先；BN=256 的两个 BM64
变体反而更慢（大 BN 在少数大 expert 上收益不足以抵消块数/占用损失）。

### 均匀路由对照（关键反证）

| 路由 | 旧 BM128/BN256 | BM64/BN128 | 结论 |
|---|---:|---:|---|
| **真实（偏斜）** | 7.384 ms | **7.115 ms** | BM64 快 +3.6% |
| 均匀随机 | **7.229 ms** | 7.502 ms | BM64 慢 3.6% |

同一组权重/输入，只换路由分布，排序**完全反转**。实验 #3 的 tile 是用均匀
随机路由扫出来的，因此当时得到 BM128/BN256；真实路由下最优 tile 确实不同。

### 跨层复核（旧 vs BM64/BN128/G1/w8，4 轮交替）

| 层 | 旧 ms | 新 ms | 增益 |
|---|---:|---:|---:|
| L0 | 7.4985 | 7.3267 | +2.29% |
| L10 | 7.4403 | 7.3376 | +1.38% |
| L30 | 7.7784 | 7.5379 | +3.09% |

L20 的 +3.64% 不是层特例；各层都是正增益（+1.4~+3.1%）。

## 3. M=676（真实路由子样本）

真实 32K 请求没有 M=676 的 chunk；从 L20 的 7392 行中按固定种子随机取 676 行
（保持偏斜）。分布：min 0 / median 0 / p90 49 / max 525，107/256 expert 非零。

| 配置 | long median ms | vs 旧 |
|---|---:|---:|
| BM32 / BN128 / G1 / w4（**现生产**） | **1.0902** | +0.43% |
| OLD_PROD（同一配置，重复测量） | 1.0949 | 0.00% |
| BM32 / BN128 / G8 / w4 | 1.1077 | −1.16% |
| BM32 / BN64 / G1 / w4 | 1.1340 | −3.57% |
| BM32 / BN64 / G8 / w4 | 1.1477 | −4.82% |

现 entry 已是真实路由下的最优；`BM32/BN128/G1/w4` 与 `OLD_PROD` 是**同一个
配置**，两者差 0.43% 就是本微基准的 run-to-run 噪声底。**676 entry 不改**。
注意：真实路由下 676 的绝对时间 1.09 ms，比均匀路由的 1.50 ms **快 27%**
（偏斜只激活少数 expert），再次说明合成均匀基准会高估该 shape 的耗时。

## 4. 正确性（逐位）

同一组真实 hidden states / topk，旧 vs BM64/BN128：

| M | bit_equal | maxabs | 不同元素数 |
|---|---|---|---|
| 7392 | **True** | 0.0 | 0 |
| 676 | True（配置相同） | 0.0 | 0 |

int8 dot + int32 累加，tile/GROUP 顺序不影响结果，实测 maxabs = 0。

## 5. 端到端同场 A/B（160W，旧 entry vs 新 entry，各重启一次）

两个 arm 除 `7392` entry 外完全一致（`/home/magicdian/moe-tuned-ab-old` /
`-ab-new`，其余 key 全部保留）。重启后先跑一次 32K warmup（丢弃），HBM ≤74°C
后连续 4×32K（32 output token）；256K 每次前等 HBM ≤85°C，共 3 次（16 output
token）。括号为起始 HBM memory 温度。

### 32K 热 prefill tok/s

| run | 旧（M128/BN256） | 新（M64/BN128） |
|---|---:|---:|
| 1 | 5617.7 (75°C) | 5681.2 (74°C) |
| 2 | 5843.3 (75°C) | 5853.4 (76°C) |
| 3 | 5831.7 (76°C) | 5839.9 (77°C) |
| 4 | 5818.5 (77°C) | 5823.2 (77°C) |

温度对齐：76°C **+0.37%**；77°C **+0.09~0.28%**；run2–4 中位 5831.7 → 5839.9
= **+0.14%**。全部在 run-to-run 噪声内。

### 256K prefill tok/s

| arm | run1 | run2 | run3 | median |
|---|---:|---:|---:|---:|
| 旧 | 5217.1 (78°C) | 5145.4 (84°C) | 5113.5 (85°C) | **5145.4** |
| 新 | 5179.0 (77°C) | 5079.6 (83°C) | 5087.2 (82°C) | **5087.2** |

新 entry **−1.13%**（且新 arm 起始温度更低，按温度校正后差距只会更大）。

### 判定

32K +0.1~0.4%、256K −1.1% → **E2E 增益 <1%**。按规则**不采纳**，生产保留
M128/BN256。生产 JSON 自始至终未修改（A/B 用独立目录）。

## 6. 为什么 kernel +3.6% 没有变成 E2E +1%

- 32K 预填的 MoE kernel 占比不足以放大 3.6%：按实验 #3 的“+9% kernel → +1.6%
  E2E”比例推算，+3.6% 只对应约 **+0.6% E2E**；实测 +0.1~0.4%，同量级。
- 本次机器状态比实验 #5 时更好（32K 约 5,83x，而非 5,67x），非 MoE 部分更快，
  MoE 占比进一步被稀释。
- 256K 略负说明该 tile 在大 batch 连续负载下没有真实收益；可能与 LDS/占用率
  在更热时钟下的表现有关（与实验 #3 的 profiler 反转同理，不能只看微基准）。

## 7. 文件改动

**仓库（homelab-cdna2）**

- 新增 `scripts/bench_moe_int8_real_routing.py`（真实路由扫描 + 逐位校验 +
  跨层复核；`--cross-layer` / `--bitexact --new7392 ...`）。

**VM**

- venv：`.../vllm/model_executor/layers/fused_moe/routed_experts.py` 加
  env-gated hook；**备份** `routed_experts.py.bak.20261207-010255`（原始文件）。
  Hook 在 `MOE_ROUTING_DUMP` 未设置时零开销，**保留**（方便下次复扫）。
- 新增 `/home/magicdian/bench_moe_int8_real_routing.py`、`ab_bench.sh`。
- 新增 A/B 目录 `/home/magicdian/moe-tuned-ab-old/`、`/home/magicdian/moe-tuned-ab-new/`
  （只改 7392 entry，其余 key 与生产一致；生产目录未改）。
- 路由产物：`/tmp/moe_routing_L{0,10,20,30}.pt`、`/tmp/moe_routing_layers.jsonl`；
  A/B 原始输出 `/tmp/ab-old-out.txt`、`/tmp/ab-new-out.txt`。
- **未改** production JSON、TunableOp CSV/env、union/indexer、160W；未提交 git。

## 8. 服务状态

- 生产：`VLLM_TUNED_CONFIG_FOLDER=/home/magicdian/moe-tuned`（**旧 7392 entry
  M128/BN256**，676 entry 不变），union+indexer，chunk 8192，0.95，160W。
- `/health` 200；`GPU KV cache size: 1,137,527`；`Using TRITON Int8 MoE backend`；
  1 个 EngineCore。
- `dmesg` amdgpu fault/error/reset 计数 **70（最后一次 12-06 15:41，实验前；
  本实验无新增）**；`Max Graphics Package Power 160.0 W`。
- GPU 锁 `/tmp/qwen4-gpu.lock` 已释放。

## 9. 结论 / 风险 / 下一步

**结论：无收益，保留旧 entry。** 真实路由重扫证明了 tile 排序对路由分布敏感
（真实 vs 均匀完全反转），但 BM64/BN128 的 +3.6% kernel 增益在 160W 端到端被
稀释到 <1%，256K 还略负。

风险 / 注意：

1. **路由分布来自重复文本基准**（SR-IOV 重复段），偏斜可能被放大；自然文本
   下 BM64 的优势可能更小，甚至回到 BM128/BN256。不要据此认为 BM64 普适。
2. 真实路由下 676 的绝对耗时（1.09 ms）比均匀路由（1.50 ms）低 27%；以后做
   MoE 微基准应优先用真实路由 dump，而不是均匀随机。
3. 本实验再次确认：**微基准 tile 排序 ≠ E2E**。判据用同场 32K/256K 连续负载。
4. 若将来更换服务 prompt 结构或 chunk 大小，路由分布会变，需重新 dump + 重扫。
5. Hook 保留在 venv（env-gated）；升级/重建 venv 会丢失，原始备份在同目录。

## 10. 复现

```bash
# 1) dump 真实路由（venv hook 已保留；服务需重启并设置 MOE_ROUTING_DUMP=1）
export MOE_ROUTING_DUMP=1
#    ... 其余生产 env 不变 ...
#    跑一次 32K 后：
ls /tmp/moe_routing_L{0,10,20,30}.pt /tmp/moe_routing_layers.jsonl

# 2) 真实路由微基准（停服务、拿 GPU 锁）
export LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib64
~/vllm033/bin/python ~/bench_moe_int8_real_routing.py --cross-layer
~/vllm033/bin/python ~/bench_moe_int8_real_routing.py --bitexact \
  --new7392 '{"BLOCK_SIZE_M":64,"BLOCK_SIZE_N":128,"BLOCK_SIZE_K":128,
  "GROUP_SIZE_M":1,"num_warps":8,"num_stages":2,"waves_per_eu":0,
  "matrix_instr_nonkdim":16,"kpack":2}'

# 3) E2E A/B（两个 JSON 目录，除 7392 外一致）
~/ab_bench.sh old    # VLLM_TUNED_CONFIG_FOLDER=/home/magicdian/moe-tuned-ab-old
~/ab_bench.sh new    # VLLM_TUNED_CONFIG_FOLDER=/home/magicdian/moe-tuned-ab-new
```
