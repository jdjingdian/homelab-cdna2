# Qwen4 indexer K 连续化（pack）实验（2026-12-07）

## 结论

- **实现正确：packed scorer 与当前 scorer 在算子级 bit-exact。** 真实 256K
  dump 最后 512 行：logits **maxerr 0.0**、逐位相等、visible/mask 一致、
  top-512 **零 flip**；25 组 shape 扫描（cols 2K–61K、rows 32–7392、ramp
  visible）同样全部逐位相等。
- **256K 有提升，32K 中性。** 160W 下 256K median **4,545**（基线 4,253，
  **+6.9%**；同会话 pack OFF median 4,055，**+12%**）；32K 热 median
  **5,531**（基线 5,400，+2.4%，噪声内）。冷启动首个 32K 请求因新 kernel
  JIT 反而慢约 10%。
- **增益真正来源是 `BLOCK_N=128`，不是 K 连续化。** 部署的 paged scorer
  走 `qsa_indexer_gemm` 默认 `block_n=64`（`qsa_mqa_paged` 没传 block_n）。
  BN64→BN128 使 indexer scorer 快 ~2.4–2.8×；而在 BN=128 下，paged gather
  与 packed 几乎同速（0.77 vs 0.81 ms @512 行），连续化本身只有 0–7%，
  pack 额外 0.06 ms。这是本实验最重要的结论，建议统筹随后评估“直接把
  paged scorer 改成 BN=128、去掉 pack”的等价方案。
- **端到端 greedy 不逐字一致**（union=1，tag `qapk`）：pack ON 输出中文续写，
  pack OFF 输出英文续写。根因不是 pack 有损，而是既有
  `top_k_per_row_decode` 的 top-512 **顺序**随显存分配历史变化（atomicAdd
  排序），logits 与 top-k **集合**完全相同（0/4096 行集合不同），只有顺序
  不同；该顺序再喂给 union/attention 后在低置信首 token 上翻转。属于既有
  union/attention 的敏感性问题，和“union 2 ulp 可能改低置信续写”同一类。

## 设计

新增 `ops/qsa_indexer_pack.py`（venv），在 `qsa.py` 里接线：

1. **pack kernel**（`_qsa_indexer_pack_kernel`）
   - 把 `k_cache` 逻辑列 `[0, columns)` gather 成连续
     `(columns, head_dim)` bf16；页表映射沿用 `page_table`，
     `physical_page * stride_cache_block` 用 int64；无效列写 0；无 host sync。
   - grid 按列切 `BLOCK_N=128`，`BLOCK_D=next_pow2(head_dim)`，w4。
   - `qsa_indexer_pack(k_cache, page_table, columns)`。
2. **packed scorer**（`_qsa_indexer_gemm_packed_kernel` /
   `qsa_indexer_gemm_packed`）
   - 与 `qsa_indexer_gemm` 相同的 `BLOCK_M=32 / BLOCK_N=128 / w4`、4 个 head
     复用同一 K tile、per-row `visible` 掩码、`-inf` 语义。
   - K tile 仍按 `[BLOCK_D, BLOCK_N]` 形状和同一 mask 载入，只是地址从
     paged gather 换成连续 buffer，dot 操作不变。
3. **集成**（`qsa_select_paged_tokens`）
   - 在行切片循环**之前** pack 一次；循环里每个 slice 传 `k_packed=`。
   - gate：单请求 `page_table.shape[0]==1`、bf16、`rows>=32`、`head_dim<=128`。
   - env `VLLM_QSA_INDEXER_PACK` 控制（默认开；`0` 走原 paged scorer 做 A/B）。
   - decode / 多请求 / fp8 仍走原 paged 路径。

## 算子级正确性（真实 256K dump）

`/tmp/qsa_indexer_dump.pt`：`q=(7392,4,128)`、`k_cache=(1089,264,1,128)`、
`page_table=(1,996)`、`columns=61056`、`compress_ratio=4`。取最后 512 行：

| 检查 | 结果 |
|---|---|
| pack buffer vs 直接 reference gather | 逐位相等（maxerr 0.0） |
| logits vs 当前 packed/paged scorer | **maxerr 0.0，逐位相等** |
| visible / finite mask | 完全一致 |
| top-512 索引 | **完全一致（flip 0）** |
| `qsa_mqa_paged(..., k_packed=)` 全路径 | 逐位相等 |

shape 扫描 25 组（cols ∈ 2K/4K/8K/16K/61056，rows ∈ 32/128/1024/4096/7392，
ramp visible）：paged BN64、paged BN128、packed BN64、packed BN128 四种组合
**全部逐位相等，0 个反例**。即 BN 与连续性都不改变数值。

## 微基准（真实页表，cols=61056，单次调用）

| rows | paged BN64（部署） | paged BN128 | packed BN64 | packed BN128 | pack |
|---:|---:|---:|---:|---:|---:|
| 512 | 1.96 ms | 0.77 ms | 1.97 ms | **0.81 ms** | 0.057 ms |
| 4096 | 18.80 ms | 6.96 ms | 17.90 ms | **6.76 ms** | 0.058 ms |

- packed BN128 vs 部署：**2.4×（512 行）/ 2.8×（4096 行）**；
  TFLOPS 约 16.3 → **39.7**（512 行）、13.6 → **37.9**（4096 行）。
- pack 开销 0.06 ms，占 scorer 的 0.3%（4096 行）～3%（512 行）。
- **同 BN 下连续化只快 0–7%**：BN64 时 1.96→1.97（无差）、18.80→17.90
  （+5%）；BN128 时 paged 0.77 vs packed 0.81（512 行，pack 反而略慢），
  6.96 vs 6.76（4096 行，pack 略快）。→ 真正杠杆是 BN=128。

## 端到端（160W，1M profile、chunk 8192、0.95、MoE 8192、8 输出）

| 配置 | 32K 冷 | 32K 热 | 256K |
|---|---:|---:|---:|
| 基线台账（质量修复后） | — | 5,400 | 4,253（3.9–4.3K） |
| pack OFF（本会话） | 5,407 | 5,379 | 4,440 / 3,671 |
| **pack ON** | 4,877（JIT） | 5,287 / 5,531 / **5,583** | 4,692 / 4,302 / 4,778 / 4,398 / **4,964** / 4,429 |

- **32K 热**：ON median **5,531** vs 基线 5,400（+2.4%），vs 同会话 OFF
  5,379（+2.8%）；在噪声内，基本中性。
- **256K**：ON median **4,545** vs 基线 4,253（**+6.9%**）；vs 同会话 OFF
  median 4,055（**+12.1%**）；最好 4,964（较基线 +16.7%）。背靠背波动大
  （HBM 87–90°C，±8%）。
- **冷启动代价**：ON 首个 32K 4,877 vs OFF 5,407（约 −10%），是 pack 与
  packed scorer 两个新 kernel 的 JIT。热态不受影响。
- decode 数值在 8-token 短序列下抖动大（36–82），不影响 prefill 结论。

## 质量 A/B（tag `qapk`，31,828 prompt，greedy 32 token）

| | greedy 32 token |
|---|---|
| pack ON（union=1） | `中文：SR-IOV 是一种 PCIe 硬件虚拟化标准。它允许一个物理设备呈现多个虚拟功能…` |
| pack OFF（union=1） | ` SR-IOV is a PCIe standard for hardware virtualization. It allows one physical device…` |

**不逐字一致。** 首 token logprob（`quality_logprob.py`）：

| | 首 token | 第二 |
|---|---|---|
| pack OFF | ` SR` −1.052 | `2` −2.302 |
| pack ON（max_tokens=1） | ` SR` −1.735 | `0` −2.110 |
| pack ON（max_tokens=32） | 实际选中文分支 | — |

首 token 分布很平（前几名差约 0.4–1.2 nat），属于低置信；同一 ON 进程在
`max_tokens=1` 与 `32` 下首 token 都能不同，说明该边界对微扰极敏感。

**根因定位（离线实测）**：

- logits 逐位相等（maxerr 0.0）；
- top-512 **集合完全一致**（14 个 slice、3,784,704 项，集合差异 0），但
  **有序数组有 76% 位置不同**；
- 同一条代码路径重复跑，只要中间换过一次显存分配，top-k 顺序就会变
  （`top_k_per_row_decode` 用 atomicAdd 分配输出位置，跨 block 顺序不定）；
- expand 后的 2048 token **集合 0/4096 行不同**，只有顺序不同。

因此 pack 本身无损；端到端翻转来自既有 top-k 输出顺序 → union/attention
求和顺序 → 低置信 token 的 near-tie 翻转。这与质量门里 union 的
“2 ulp 数值等价、可能改变低置信 greedy 续写”是同一类风险。若必须逐字
可复现，需要在 top-k 之后做确定性排序/canonical order（独立改动，未做）。

服务侧确认 union 与 pack 都实际生效：本次 90 分钟内新增的 Triton 编译缓存
含 `_union_attn_kernel`（3）、`_qsa_indexer_gemm_packed_kernel`（5）、
`_qsa_indexer_pack_kernel`（2），说明 union 路径与 packed scorer 都在跑
（EngineCore 的 `/proc` environ 看不到 `VLLM_QSA_UNION` 是 vLLM spawn
的展示问题，实际生效）。

## 决策与后续

- **保留 pack ON**：算子级 bit-exact、256K 有实际提升、代价仅 0.06 ms +
  `columns×128×2B` buffer（61K 列 15.6 MB；1M 26 万列约 67 MB）。
- **强烈建议后续实验**：把现有 paged scorer 的 `block_n` 显式设为 128
  （`qsa_mqa_paged` 调用 `qsa_indexer_gemm(..., block_n=128)` 或改默认值），
  应能拿到同样 ~2.4–2.8× 的 indexer 加速，且不需要 pack buffer / 额外
  kernel；届时可评估直接去掉 pack。
- 若需要 32K 冷启动不退化：做 JIT 预热（autoloop #7 已列）。
- 质量若要逐字一致：需修 `top_k_per_row_decode` 的确定性顺序（独立任务）。

## 统筹复核：paged BN=128（无 pack）

按上面的建议，把 `qsa_indexer_gemm` 的 `block_n` 默认从 64 改成 **128**，
`VLLM_QSA_INDEXER_PACK=0`，union+indexer 重启，160W：

| 配置 | 32K 热 | 256K |
|---|---:|---:|
| 旧 paged BN64（基线） | 5,400 | 4,253 |
| packed BN128 | 5,531 | 4,545（median） |
| **paged BN128（无 pack）** | **5,590** | **4,784 / 4,002（median 4,393）** |

- 微基准同 BN 下 paged 0.77ms vs packed 0.81ms（512 行），端到端在噪声内
  等价；**2.4–2.8× 的 indexer 加速来自 BN=128，不是连续化**。
- 决策：**保留 BN=128，pack 代码默认关闭**（`VLLM_QSA_INDEXER_PACK=0`），
  省 67MB buffer 和两个 kernel 的冷启动 JIT。pack 模块保留作参考。
- 256K 两次 4,784 / 4,002 波动很大（HBM 87–90°C）；后续 256K 测量前等
  memory temp ≤85°C，或先跑 128K 做快速迭代。
- 台账 #1 记为 **BN=128**：32K +3.5%，256K median +3.3%（最好 +12.5%）；
  微基准支持的 indexer 加速是 2.4–2.8×。

## 文件清单

VM（venv，原件已备份）：

- 新增 `vllm/models/qwen4_exp/amd/ops/qsa_indexer_pack.py`
- 修改 `vllm/models/qwen4_exp/amd/ops/qsa.py`
  （备份 `qsa.py.bak.pack.202612061822`；改动见 diff）

仓库副本：

- `patches/qsa_indexer_pack.py`（与 venv 同 md5 `44425d62…`）
- `patches/qsa-indexer-pack.diff`（qsa.py 集成 diff）

## 复现

```bash
# 离线 bit-exact（需 GPU 空闲；服务在跑时 512 行也可）
~/vllm033/bin/python scripts/check_indexer_pack_bitexact.py
# 微基准
~/vllm033/bin/python scripts/bench_indexer_pack.py
# 端到端（paged BN=128，pack 默认关）
~/vllm033/bin/python bench_qwen4_ctx.py 32768 <nonce> 8
~/vllm033/bin/python bench_qwen4_ctx.py 260000 <nonce> 8
# 质量
~/vllm033/bin/python quality_ab.py 32768 qapk 32
~/vllm033/bin/python quality_logprob.py 32768 qapk
```
