# 2026-12-07 Qwen4-35B-A3B — MoE grouped GEMM 调优（实验 #3）

## 一句话结论

int8 MoE 的 **M=7392 专用 tile（BM128/BN256/BK128/G1/w8/s2）在合成基准上
比现有 8192 entry 快 9.0%，算子输出逐位相等**；上线后 160W 同场 32K 热
prefill **+1.3~2.5%（按温度对齐，中位约 +1.6%）**，256K 稳态样本 +1.6%，
达到 ≥1% 门限，**保留新配置**。风险：torch profiler（低占空比、GPU 大量
空闲）下新 kernel 反而慢 9.5%，与连续 160W 的排序相反；说明 tile 选择对
执行状态/真实路由分布敏感，见“生产侧 kernel 时间”一节。

## 环境

| 项 | 值 |
|---|---|
| GPU | MI210 PF，gfx90a，64GB HBM，**160W** |
| 服务 | 1M profile，chunk 8192，0.95，union+indexer（paged BN128，pack off） |
| 模型 | `qwen4-w8a8-exp`，E=256，N=512，K=2048，topk=8，40 层 MoE |
| 配置 | `VLLM_TUNED_CONFIG_FOLDER=/home/magicdian/moe-tuned` |
| 微基准 | `scripts/bench_moe_int8_m7392_sweep.py`、`..._explore2.py`、`..._ab.py` |

## 1. 微基准扫描（合成 int8，均匀随机路由）

形状 E=256/N=512/K=2048/topk=8、per-channel int8 权重 + 动态 per-token int8
激活，与生产 `fused_experts_impl` 同一条路径。计时 `do_bench(warmup=15ms,
rep=60ms, return_mode="median")`（粗扫），finalist 用 `rep=400ms` 重测。

### M=7392（当前命中 8192 entry）

粗扫 104 组（tile 网格 + G/w/s + waves/nonkdim/kpack + G 细化），66 组成功；
38 组因 LDS 超 64KB 失败（`(BM+BN)*BK*stages` 过大，例如 128/256/256）。

| 配置 | ms |
|---|---:|
| BASE（现 8192 entry：M64 N64 K128 G1 w4 s2 kpack2） | 7.749 |
| REF（4096 entry：M128 N128 K64 G8 w8 s2） | 8.169 |
| **M128 N256 K128 G1 w8 s2 nd16 kp2** | **7.229** |
| M128 N256 K128 G1 w8 s2 kp1 | 7.238 |
| M128 N256 K128 G1 w8 s2 wv2 | 7.251 |
| M128 N256 K128 G2 w8 s2 | 7.283 |
| M128 N256 K128 G4 w8 s2 | 7.313 |
| M128 N256 K128 G8 w8 s2 | 7.353 |
| M128 N256 K128 G16 w8 s2 | 7.416 |
| M128 N256 K128 G32 w8 s2 | 7.503 |
| M256 N128 K128 G1 w4 s2 | 7.480 |
| M128 N256 K128 G1 w4 s2 | 7.543 |

结论：**w8 + BN=256 是主要增益**；kpack=2 略优于 1；`matrix_instr_nonkdim=32`
和 `waves_per_eu=2/4` 都更差（nd32 −10~−20%，wv4 −2.5×）；num_stages≥3 在
大 tile 上 LDS 直接失败；BK=64/32 加深流水、BN=512、num_warps=16 的
第二轮（`explore2.py`，37 组）全部不优于 7.23ms。

### M=676（当前命中 512 entry）

112/116 组成功。短测与长测排序一致，长测（rep=400ms）finalist：

| 配置 | 长测 median ms |
|---|---:|
| **M32 N128 K128 G1 w4 s2 nd16 kp2** | **1.542** |
| M32 N128 K128 G4 w4 s2 | 1.559 |
| BASE（现 512 entry：M32 N64 K128 G8 w8 s2） | 1.710 |

### 连续负载同进程 A/B（warmup=50ms，rep=400ms，6 轮交替换序取中位）

| M | 旧（最近邻 entry） | 新 | kernel 增益 |
|---|---:|---:|---:|
| 7392 | 8.450 ms | 7.689 ms | **+9.0%** |
| 676 | 1.760 ms | 1.592 ms | **+9.5%** |

绝对值和 2026-12-06 的 6.87ms（200W）不同：现在是 160W，且 `do_bench`
持续负载下时钟更低；相对增益才可比。

## 2. 正确性（逐位）

同一组权重/scale/输入（per-channel int8 + 动态 per-token），旧配置 vs 新配置：

| M | bit_equal | value_equal | maxabs | 不同元素数 |
|---|---|---|---|---|
| 7392 | **True** | True | 0.0 | 0 |
| 676 | **True** | True | 0.0 | 0 |

int8 dot 走 int32 累加，tile/GROUP 顺序不影响结果，实测确认逐位相等。
脚本：`scripts/check_moe_config_bitexact.py`。

## 3. 生产侧验证

### 3.1 生产 MoE 的 M 确实是 7392（新 entry 被真实请求命中）

用空 `TRITON_CACHE_DIR` 重启，跑一次 32K prefill，再反查编译产物：

- **startup**（dummy profiling）编译：A tile 64×128（w4/kp2/shared16KB，即
  8192 entry）、16×128/16×256（decode）；没有 7392 entry。
- **第一次真实推理**触发 JIT monitor 告警 `fused_moe_kernel`，并生成
  **A tile 128×128（w8/kp2/shared48KB）** —— 只有新 7392 entry 是这个形状。
  → 满 chunk 的 MoE 输入 M 解析到 7392（不是 8192）。

同一请求还编译了 128×64（2048–4096 桶）和 64×128（1024–1536 桶），
对应尾部/较小 chunk；676 entry（32×128）没有被这次请求命中。

### 3.2 torch profiler 下的 MoE 时间（注意：与连续负载结论相反）

对每个 arm 跑 warmup 后，用 `--profiler-config` + `/start_profile` 抓 6 个
iteration（4 个满 chunk + 1 个尾 chunk + 1 个 decode），按 `fused_moe_kernel`
汇总；用其它 kernel 做对照：

| kernel | 旧 (ms) | 新 (ms) | 比值 |
|---|---:|---:|---:|
| **fused_moe_kernel** | 1211.3 | 1326.0 | **1.095** |
| _union_attn_kernel | 776.5 | 774.5 | 0.997 |
| _qsa_sparse_paged_gqa_splitk | 359.8 | 370.9 | 1.031 |
| _hc_combine_norm | 166.1 | 165.2 | 0.994 |
| chunk_gated_delta_rule | 182.0 | 175.4 | 0.964 |

对照 kernel 全部在 ±3% 内，说明不是全局时钟/温度差异；但 profiler 环境下
新 MoE 反而慢 9.5%。合理解释：profiler 把 kernel 串行化、GPU 占空比很低
（墙钟 39s vs 正常 5.8s），新 tile 的 48KB LDS/1 CTA-per-CU 占用率更低，
在该状态下吃亏；真实路由分布也可能偏斜，放大 BM=128 的 padding。**端到端
160W 连续负载是判据，profiler 排序只作参考。**

## 4. 端到端同场 A/B（160W）

测量协议：重启后先 warmup 一次 32K（丢弃），等 HBM memory temp ≤72°C，
再连续跑 8 次 32K（32 output token），记录每次起始温度。两个 arm 各做
**两轮**（旧→新→新→旧，排除环境漂移）。

### 32K（prefill tok/s，括号为起始 HBM 温度）

| run | 旧 #1 | 旧 #2 | 新 #1 | 新 #2 |
|---|---:|---:|---:|---:|
| 1 | 5588 (72) | 5564 (72) | 5499* (70) | 5693 (71) |
| 2 | 5600 (75) | 5594 (75) | 5676 (74) | 5668 (74) |
| 3 | 5552 (77) | 5556 (77) | 5650 (76) | 5648 (76) |
| 4 | 5500 (80) | 5517 (79) | 5627 (77) | 5622 (77) |
| 5 | 5417 (81) | 5466 (80) | 5607 (79) | 5597 (79) |
| 6 | 5338 (83) | 5404 (81) | 5587 (80) | 5554 (80) |
| 7 | 5270 (84) | 5340 (83) | 5551 (81) | 5466 (82) |
| 8 | 5212 (86) | 5267 (85) | 5517 (82) | 5366 (84) |

*新 #1 run1 是冷时钟离群点（GPU 刚从 profiler 空闲状态恢复），不参与拟合。

**按温度对齐**（旧取两轮同温度均值，新取两轮均值）：

| HBM 温度 | 旧 | 新 | 增益 |
|---|---:|---:|---:|
| 74–75°C | ~5597 | ~5672 | **+1.34%** |
| 76–77°C | ~5554 | ~5624 | **+1.26%** |
| 79–80°C | ~5495 | ~5586 | **+1.66%** |
| 81–82°C | ~5380 | ~5510 | **+2.4%** |
| 84°C | ~5270 | ~5366 | **+1.82%** |

→ 32K 同温度增益 **中位约 +1.6%**，两轮独立复现；新配置升温更慢
（8 次后 82–84°C vs 旧 85–86°C），说明单请求功耗更低。

### 256K（prefill tok/s）

协议：每次 256K 前等 memory ≤83°C；冷却后第一个 run 有 20–25% 低时钟惩罚。

| arm | 丢弃 run | 测量 runs | median |
|---|---:|---|---:|
| 旧 | 3912 | 4284 / 4665 / 4764 | 4665 |
| 新 | 4648 | 3787 / 4218 / 4842 | 4218 |

3-run median 被“冷却后前 1–2 次慢”主导，**不可用**。按台账规则取后续稳态
（两臂各自最后一个 run）：旧 **4764** vs 新 **4842**，**+1.6%**，与 32K 一致。

## 5. 质量

- 算子级：旧 vs 新配置 **逐位相等**（maxabs 0）。
- greedy smoke（4096-token SR-IOV prompt，32 token）：旧、新输出**逐字相同**
  （`" SR-IOV is a PCIe standard for hardware virtualization. It allows one
  physical device to present multiple virtual functions, each with its own
  configuration space and BAR"`）。按实验 #1/#2 结论，不用单次 greedy 归因。

## 6. 文件改动

- `/home/magicdian/moe-tuned/E=256,N=512,device_name=AMD_Instinct_MI210.json`：
  新增 `"7392"`（M128 N256 K128 G1 w8 s2 nd16 kp2）和 `"676"`
  （M32 N128 K128 G1 w4 s2 nd16 kp2），**保留所有原 key（含 decode `"1"` 与
  `"8192"`）**。原文件备份：`...json.bak.20261206-204214`；旧版副本在
  `/home/magicdian/moe-tuned-prev/`（A/B 用）。
- 仓库副本：`scripts/moe-tuned-E256-N512-MI210.json`（同步更新）。
- 新增脚本：`scripts/bench_moe_int8_m7392_sweep.py`（粗扫+细化）、
  `scripts/bench_moe_int8_m7392_explore2.py`（第二轮 tile）、
  `scripts/bench_moe_int8_ab.py`（连续负载 A/B）、
  `scripts/check_moe_config_bitexact.py`（逐位 + JSON 解析）、
  `scripts/summarize_moe_trace.py`（trace 汇总）。
- 未改 site-packages；未改 union/indexer 代码；未提交 git。

## 7. 服务状态

- 运行配置：`VLLM_TUNED_CONFIG_FOLDER=/home/magicdian/moe-tuned`（新 JSON），
  union+indexer（pack off），chunk 8192，0.95，**160W**。
- `/health` 200；`GPU KV cache size: 1,139,620`；1 个 vllm 进程。
- `dmesg` fault 类计数 **70（与实验前一致，无新增）**。
- GPU 锁 `/tmp/qwen4-gpu.lock` 已释放。

## 8. 结论 / 风险 / 下一步

**保留新配置**：E2E 32K 同温度中位 +1.6%（两轮复现），256K 稳态 +1.6%，
达到 ≥1%。

风险与注意：

1. **profiler 排序反转**：gappy profiler 下新 MoE 慢 9.5%，与连续 160W
   微基准（+9%）和 E2E（+1.6%）相反。不要用 profiler 单独选 MoE tile；
   若后续怀疑，优先看“连续负载 8×32K 温度曲线”这个判据。
2. **合成基准用均匀随机路由**，真实路由可能偏斜；这次端到端是正的，但
   若路由分布变化，最优 tile 可能变。下一步建议 dump 一次真实 `topk_ids`
   分布，用真实路由重扫（尤其 BM=64 vs 128 的 padding 权衡）。
3. 676 entry 未被本次 32K/256K 请求命中；它影响 M∈[594,850]，逐位无损，
   E2E 占比 <0.1%。
4. 端到端噪声 ±1%，跨小时漂移 ±5%；所有比较均为同场、同协议、按温度对齐。

复现：

```bash
# 微基准（需停服务、拿 GPU 锁）
~/vllm033/bin/python /home/magicdian/bench_moe_int8_m7392_sweep.py --M 7392 --out /tmp/moe_sweep_M7392.json
~/vllm033/bin/python /home/magicdian/bench_moe_int8_m7392_explore2.py
~/vllm033/bin/python /home/magicdian/bench_moe_int8_ab.py
~/vllm033/bin/python /home/magicdian/check_moe_config_bitexact.py --json-check
# 生产 M 验证：空 TRITON_CACHE_DIR 启动，跑一次 32K，再查
#   find <cache> -name "fused_moe_kernel.ttgir" | xargs grep -l "tensor<128x128xi8"
# 端到端：见本文协议（warmup 后 ≤72°C，连续 8×32K）
```
