# Qwen4 indexer logits + top-k 优化/融合（200W，实验 #10 / 台账 #8）

## 结论

**无收益（<1%），全部回退。** 生产代码未改，服务仍是 200W 全量配置
（Triton union build + BN128 + MoE tuned + TunableOp CSV，chunk 8192，1M，0.95）。

200W 下 top-k 只占 **2.2% E2E**（不是 160W profile 的 3.4%），且
`topKPerRowDecode<512>` 已经是 **4 个纯带宽 pass**（实测 3.14 ms / 1.81 GB，
有效 2.3 TB/s，超过 HBM 峰值说明有 L2 复用），理论上的最好情况也只是
省 ~1.1%（2 pass）。三条路线实测全部更慢：

| 路线 | 结果 | 原因 |
|---|---|---|
| 两阶段 radix（`tl.histogram` 2048 bin + 原子落位 + 二级精化） | **29.6 ms** vs 旧 3.14 ms（9.4× 慢） | Triton shared-memory histogram ≈ 19 G elem/s（4.51 亿次 shared atomic），是纯读的 30 倍 |
| 阈值预筛（row max → compact → 旧 kernel 跑 4096 宽候选） | 估算 1.2–2.2 ms（1.4–2.6×），不稳 | 紧凑化本身要 per-element atomic（实测 3.4 ms）或 per-chunk cumsum（约 5G int op），都 ≥ 省下的一个 pass |
| 打分 || top-k/expand 双流流水 | **2.758 s** vs 2.624 s（**−5.1%**） | 打分核占满全部 CU，辅助流只能交错；`record_stream` 还有分配器抖动 |
| 行切片工作区大小 | 128→256 MB：261.8→257.3 ms/层（**0.12% E2E**） | 低于噪声，不上线 |

## 量化（200W，真实 256K dump）

数据：`/tmp/qsa_indexer_dump.pt`（真实 256K 尾段 chunk，`rows=7392`、
`columns=61056`、`visible 59136–60984`）。服务已停，单卡独占。

| 项 | 数值 |
|---|---|
| 打分 `_qsa_indexer_gemm_kernel` | **10.6 ms**/次，写 logits 1.81 GB（≈43.6 TFLOPS，compute-bound） |
| `topKPerRowDecode<512>` | **3.14 ms**/次（1.81 GB × 4 pass ⇒ 有效 2.31 TB/s，> HBM 1.64 TB/s ⇒ 部分 L2） |
| `torch.topk` 参考 | 13.3 ms（慢 4.2×） |
| 旧 kernel vs torch.topk 集合 | **重合 1.000000**（0/7392 行不同；仅顺序不同） |

**整个 256K 请求的 indexer selection（32 个列 chunk × 10 个 full-attention 层，
rows 用 7392 实测；真实 8192 rows 约 ×1.11）：**

| 组成 | 每层 | 占 37.9 s TTFT |
|---|---:|---:|
| 打分 `_qsa_indexer_gemm_kernel` (253 calls) | 172.6 ms | 4.6% |
| top-k `topKPerRowDecode<512>` (254 calls) | 82.1 ms | **2.17%** |
| expand `_expand_qsa_indices_kernel` | 5.9 ms | 0.16% |
| 合计 | 260.8 ms | 6.9% |

- logits 写 + top-k 读的流量：写 1.81 GB + 读 ≤4×1.81 GB（L2 命中后实际 HBM
  约 1.81–5.2 GB）/次；整个请求合计 ≈ 0.7 TB 量级。
- 结论：即使完全不写 logits、top-k 变 1 pass，上限也只有 ~2%；2 pass 的现实
  上限 ~1.1%，被上表的实现开销吃掉。

## 原型与实测（都在 `patches/`，均未接入服务）

### 1. `patches/qsa_topk2.py` — 两阶段精确 top-k

设计：11-bit radix 直方图（一次读）→ 每行求第 K 个所在桶 `b1`/`cnt_gt`/`need`
→ 再读一次把 `bucket>b1` 用原子槽位写入、`bucket==b1` compact 到候选缓冲
→ 用下 11 bit 精化边界（保证集合精确，只有完全相等的分数可能不同）→ `-1`
填充与旧 kernel 一致。

实测（同一 dump）：

| kernel | 时间 |
|---|---:|
| `_qsa_topk_hist_kernel`（1 读 + histogram） | **24.37 ms** |
| `_qsa_topk_select_kernel`（1 读 + 原子落位 + compact） | 4.19 ms |
| `_qsa_bound_pick/_bound_select/_pick` | 0.98 ms |
| 合计 | **29.6 ms**（旧 3.14 ms） |

`tl.histogram` 是该方案的死穴：每元素一次 shared-memory atomic，4.51 亿次
≈ 19 G/s。即使减半数据量（uint16 key）也要 12 ms。原型早期还有一个
`mask=` 语义问题（直方图全 0 → `mode_all`），但性能已否决，未继续修。

### 2. `patches/qsa_topk_pipeline.py` — scorer 与 top-k 双流重叠

`qsa_mqa_paged` 在主 stream，`top_k_per_row_decode` + `expand` 在 aux stream，
`record_stream` 保证生命周期；kernel 完全不变（集合逐位一致，顺序本来就
不确定）。

| 方案 | 10 层 × 32 chunk |
|---|---:|
| 顺序（现网） | 2.624 s |
| 双流流水 | **2.758 s（−5.1%）** |

打分核 grid ≈ 231×477 CTA 已占满 104 CU，辅助流只能填缝并增加调度/
分配器开销。MI210 单卡上这条路走不通（与台账 #8“多流重叠”预期不同，
**建议 #8 改成"仅在 compute-bound 与带宽-bound 天然互补的段落试"**）。

### 3. 阈值预筛的可行性边界（未写代码）

真实 dump 的 per-row 统计（每 256 行采样，512 名 / max）：

| 指标 | 值 |
|---|---|
| 512th/max | min 0.4659，p1 0.4706，median 0.5385，max 0.6223 |
| count(≥0.45·max) | min 680，median 2524，max 6899 |
| count(≥0.50·max) | min 313（<512，会失败），median 988，max 3974 |

- 安全阈值必须 ≤ min ratio ⇒ r≈0.45 ⇒ 候选最多 6899 ⇒ CAP 需 8192
  （每行 idx+val 各 8192×4 B；单 slice 7392 行 ≈ 242 MB×2）。
- 之后仍要用旧 kernel 在 8192 宽候选上跑 4 pass（0.42 ms），加上 1 次
  全量读（0.79 ms）和 compact 开销（≥1.5 ms）⇒ 约 2.7 ms，**没有收益**。

## 同场 200W E2E

| 场景 | 旧（实验前，同场） | 实验后（重启确认） |
|---|---:|---:|
| 32K 热 | 7,344.3 / 7,327.3 / 7,329.6（median **7,329.6**） | 7,102.3（首个）/ **7,318.8** |
| 256K | 6,882.9 / 6,826.4（median **6,854.6**，TTFT 37.8/38.2 s） | 6,854.3 / 6,795.9（median **6,825.1**，TTFT 38.0/38.3 s） |

（配置未变，不存在新旧差异；重启后的数据确认服务恢复到基线，噪声内一致。
decode 80.2 / 87.2–87.8，与基线 88–91 同档。）

## 质量 / 回退

- 未改动任何生产文件；`qsa.py` / `qsa_indexer_gemm.py` / 启动脚本 mtime 不变。
- 原型模块 `qsa_topk2.py`、`qsa_topk_pipeline.py` 只写到 venv 试跑，
  **已从 venv 删除**，仅保留在 `patches/` 作负结果记录。
- 过程中一次离线 illegal memory access（我的测试把 256K dump 的
  `visible≈60K` 配到 `columns=8192`，超出 logits 宽度；非服务、非生产代码），
  dmesg 时间 04:48:17，进程 pid 136091。服务重启前后 GPU fault 计数
  **60 → 60 不变**（最后一条仍是 04:48 的离线进程）。
- 200W 保持不变（`power1_cap=200000000`）；重启后 `/health` 200。

## 建议

1. **关闭 top-k 方向**：`topKPerRowDecode` 已是 4 个带宽 pass，任何计数/
   紧凑化在 Triton 上都比省下的 pass 更贵；除非换 AITER 的原生
   `topKPerRowPrefill<512>`（本 build 未注册 torch op，只有符号）或改 C++。
2. indexer 里更大的杠杆是 **打分核**（172.6 ms/层 = 4.6% E2E）。它已从
   49.9% 降到 4.6%，但仍是 top-k 的 2 倍；tile/打包/多请求 tiling 是下一个
   候选（注意台账 #1 的 pack≈0 结论是 160W 下测的）。
3. 多流重叠（台账 #8）在本机对“compute-bound 打分 + 带宽-bound top-k”无效，
   建议只对真正互补且互不占满 CU 的段落再试。
