# 2026-12-06 Qwen4-35B-A3B — QSA tile-union prefill 原型

## 背景

QSA sparse attention 占 32K prefill 的 23%（profile：1.299s/5.61s）。
当前 kernel 每个 program 处理一个 (query row, KV head)，`group_size=8`
（16 Q / 2 KV heads），`tl.dot` 的 M=8 在 gfx90a 上补到 MFMA 16，一半算力浪费；
同时每行独立 gather 2051 个 K/V，相邻行选中的 block 大量重叠，重复加载。

外部参考都指向同一个解法：**tile-union**。让相邻的 R 行共享它们选中 block 的
并集，每行用 membership mask 保持自己的选择，`tl.dot` 的 M 变成 R×8。

| 参考 | 结果 |
|---|---|
| SGLang #55526（SM90） | 真实 Qwen4 索引，8K chunk@32K：3.92ms→1.46ms（2.68×）；fresh 4K 4.72× |
| vLLM #55430（SM121） | kernel 1.45×，M=32 |
| AITER #6576（gfx942） | 预填 1024–16384：2.9–11× vs Triton |
| AMD MI350 FlyDSL | QSA prefill 3.1–5.7× per call；端到端 1.37×，TTFT −27% |

## 原型结果（MI210，Triton）

形状：T=8192、16 Q / 2 KV、head_dim=256、group=8、TOPK=2048（512 个 4-token
block）、page=1056。选择用合成数据：每行 512 个唯一 block，90% 来自共享 hot
池；R=8 时并集平均 3,606 token（1.76× 单行），落在 SGLang 实测的真实范围
（4k–32k 时 1.0–3.0×）内。

| 配置 | 时间 | 相对 per-row |
|---|---:|---:|
| 当前 per-row（M=8→16） | 24.48–24.62 ms | 1.00× |
| union R=2, BN=32, w4 | 17.27 ms | 1.42× |
| union R=4, BN=32, w2 | **11.32 ms** | **2.18×** |
| union R=4, BN=16, w4 | 12.80 ms | 1.92× |
| union R=8, BN=32, w4 | 12.69 ms | 1.94× |
| union R=8, BN=16, w4 | **11.00 ms** | **2.24×** |
| union R=16, BN=16, w4 | 18.11 ms | 1.36× |

- 正确性：union 输出与 fp32 逐行参考的 maxerr 4.4e-4，与当前 kernel 相同。
  （早期 0.145 的误差是合成数据允许重复 block 导致的 membership 少算，
  修正为每行唯一 block 后消失。）
- union 构建（torch 向量化版：global key sort + unique + searchsorted
  membership）：2.1–2.5 ms。生产里应做成 Triton kernel；按当前 torch 成本
  计入后净加速约 **1.8–1.9×**。
- R=16 因为并集太大（4,996 token）开始退化；R=8/BN=16 和 R=4/BN=32/w2
  是当前最优点。

## 预期端到端收益

QSA sparse attention 在 32K prefill 中占 23%。kernel 2×（净 1.8–1.9×）意味着
整体约 **−10% 到 −11%**：32K 5.95K → **6.6K 左右**。256K 时 indexer 占比更高，
收益会小一些。

## 方案清单（按投入产出）

| # | 方案 | 盘子 | 预期 | 状态/参考 |
|---|---|---|---:|---|
| A | **QSA tile-union prefill** | 23% | kernel 1.8–2.2×，整体 −10% | **原型已验证**；SGLang #55526 / vLLM #55430 / AITER #6576 |
| B | indexer scorer + top-k 融合/多行共享 | 9% | 1.3–1.5×，整体 −2–3% | AITER K1；未开始 |
| C | GDN chunked prefill 融合 | 8% | 1.4–2×，整体 −2–3% | vLLM #38787（1.7–2.4× on MI350X）、#66064、#41446 |
| D | MoE int8 自写 kernel | 21% | prefill 收益低：CDNA2 上 int8 与 bf16 峰值相同（181），计算受限；CK int8 只对 decode 带宽有利 | davetha MI210 实测：计算受限时是 wash |
| E | dense int8 | 22% | 已实测负结果：prefill 不变，decode −12% | 见 `2026-12-06-qwen4-dense-int8-negative.md` |
| F | 参数级 tuning | — | 已到顶 | QSA/MoE 配置扫描完成 |

## 下一步

1. 把 union 构建写成 Triton kernel（pack + sort + membership），去掉 torch 的
   2ms 和 host sync。
2. 集成到 `qsa_sparse_paged_attention`：按 `query_start_loc` 分 tile（不跨
   request），重叠低时回退 per-row；保留当前 kernel 作为 fallback。
3. 从模型 dump 真实 top-k 索引，用真实重叠度复核速度（当前是 90% 合成的）。
4. 端到端 32K/256K A/B，确认整体收益落在 −10% 附近。

## 真实索引复核（32K prompt，layer 3 最后一个 chunk）

从模型 dump 了真实 `topk` 索引（`QSA_DUMP_INDICES=3`，2112 行 × 2051，
token 到 31679）。真实重叠比合成数据低很多：

| R | 真实 union 平均 token | 相对单行 |
|---:|---:|---:|
| 2 | 2,753 | 1.34× |
| 4 | 4,077 | 1.99× |
| 8 | 6,588 | 3.21× |

（SGLang 报告真实 Qwen4 的 8 行并集在 4k–32k 是 1.0–3.0×；这里是长上下文的
上沿。）

真实索引下的 kernel 时间（T=2112，baseline 7.815ms）：

| 配置 | 时间 | 相对 per-row | union 构建 |
|---|---:|---:|---:|
| R=2, BN=32, w4 | 5.609 ms | 1.39× | 2.74 ms |
| **R=4, BN=32, w2** | **4.469 ms** | **1.75×** | 2.66 ms |
| R=4, BN=16, w4 | 5.037 ms | 1.55× | 2.66 ms |
| R=8, BN=16, w4 | 5.676 ms | 1.38× | 2.61 ms |

- 正确性：与当前 kernel 的 maxerr 0.001。
- **结论修正**：合成数据（90% block 重叠）给出的 2.24× 偏乐观；真实索引下
  kernel 最好 1.75×（R=4）。R=8 因为并集 3.2×、计算量反而增加，只有 1.38×。
- **当前瓶颈是 union 构建**：torch 版 2.6ms，计入后净加速只有
  `7.815/(4.469+2.66)=1.10×`。必须把它做成无 host sync 的 Triton kernel，
  目标 <0.5ms；否则真实收益会被构建吃掉。

## block 级 union 构建（无 host sync）

真实 token 每 4 个是一组（已验证 `token % 4 == 0..3`），`token // 4` 就是
block id，每行 512 个唯一 block。把构建改成 block 级、全部用 GPU 算子
（sort / diff / cumsum / scatter），不含 host sync：

| R | kernel | build | 净加速 | kernel-only | 真实并集 token |
|---|---:|---:|---:|---:|---:|
| **2, BN=32, w2** | **5.01 ms** | **0.97 ms** | **1.31×** | **1.56×** | 2,809 |
| 4, BN=32, w2 | 5.27 ms | 0.98 ms | 1.25× | 1.48× | 4,145 |
| 8, BN=16, w4 | 6.38 ms | 1.06 ms | 1.05× | 1.22× | 6,675 |

（baseline 7.81 ms，T=2112。）

- **membership 修正**：共享 block 必须给**所有**选中它的行置位，不能只给排序后
  第一次出现的那一行；修之前误差 0.56，修之后 0.0535。
- **剩余误差全部来自 tail**：union 与「当前 kernel 只喂 2048 token」的 maxerr
  是 **0.00098**；与 2051 token 基线的 0.11 是 tail（query 自己的当前 token，
  softmax 权重很大）。**生产集成必须把每个 query 的 tail 并入同一个 online
  softmax**，不能省。
- 结论：真实 kernel 1.56×（R=2），含 torch 构建净 1.31×。下一步把构建做成
  Triton（目标 <0.5ms）并加 tail pass，净收益目标 1.4×+。

## 参考：Gemini 4 Neon 的 kernel 做法

Gemini 4 Neon（Google，2026-11-18）在 kernelbench 上有 audited 结果：
SM120 cooperative megakernel（Kimi-Linear decode 36.7×）、DeepSeek NSA
sparse attention、GLM MoE；AMD 上（Strix Halo gfx1151）4.3 小时把 Inkling 2
Mini 的 prefill 做到 llama.cpp 的 5.9×、decode 1.88×，约 80% 带宽。

可借用的模式：

- **key-stationary 稀疏 attention**：按 key/block 遍历，每个 (row, block)
  写一个紧凑部分输出（int8 + scale），最后做加权 merge。和 tile-union 的
  并集遍历是同一类结构，可以合并“并集构建 + 部分输出”。
- **无 host sync、单次 launch**：所有布局/计数留在 device。
- **按 batch 大小自适应选 regime**（GEMV vs tiled），对应我们 R/BN 的
  dispatch。
- **profile → 假设 → 实现 → 数值验证** 的闭环；GEAK/AlphaEvolve 也是同样
  方法论（rocprof-compute 计数器 → LLM 分析 → 候选 → 验证）。
- 注意：不能直接调用 Neon；这里借的是结构和流程。

## 集成与崩溃修复（2026-12-06）

已把 `patches/qsa_union.py` 集成进 vLLM（venv 的
`vllm/models/qwen4_exp/amd/ops/qsa_union.py`），在 `forward_qsa` 里按
`_use_union_path` 分流；条件：单请求、`num_tokens >= 256` 且为偶数、
`logical_indices` 宽 2051、bf16 KV、形状 `(blocks, 1056, 2, 256)`、非
cudagraph capture。`VLLM_QSA_UNION=0` 可关闭。

第一次 256K 端到端跑挂了 EngineCore。dmesg 是 `no-retry page fault`
（`PERMISSION_FAULTS: 0x3`、`RW: 0x0`、client TCP），日志根因是
`hipErrorIllegalAddress`；不是 OOM，也没有 GPU reset/AER/ring timeout。

根因：**`physical_page * stride_k_block` 的 int32 溢出**。QSA KV 视图是
`(1089, 1056, 2, 256)`，`stride = (11,151,360, 1024, 512, 1)`；2^31 /
11,151,360 ≈ **192.6**，即物理页号 ≥193 就溢出。32K 首 chunk 实测
`btmax=12`；256K 请求持有约 246 页，prefill 到约 193×1056 ≈ **204K token**
时越过阈值——与“32K 正常、256K 约 23s 后崩”吻合。参考实现
`_qsa_sparse_paged_gqa_splitk_kernel` 早就有
`safe_page = ... .to(tl.int64)`，注释写明 “can overflow int32 for large
caches”；union 原型漏了这一步。

修复（`patches/qsa_union.py`）：

- union 和 tail 两处都先 `tl.maximum(phys, 0).to(tl.int64)` 再乘 stride；
- 补 `tok < TW * PAGE` / `ttok < TW * PAGE`，对齐参考 kernel 的
  `logical_page < PAGE_TABLE_WIDTH`；
- 保留两个默认关闭的诊断开关：`VLLM_QSA_STAGE_SYNC=1`（在 pre/build/kernel
  三处硬同步，用于把 fault 归因到阶段）和 `VLLM_QSA_DEBUG=1`（一次性打印
  形状/stride/索引范围/union 长度）。

修复后（1M profile，chunk 8192，0.95，单流，8 输出）：

| 场景 | TTFT | prefill | decode | 基线（无 union） | 增益 |
|---|---:|---:|---:|---:|---:|
| 32K 冷 | 5.73s | 5,694 | 89.0 | — | — |
| 32K 热 | 5.10s | 6,400 | 88.9 | 5,918–5,959 | **+7.4~8.1%** |
| 256K A | 65.4s | 3,963 | 86.5 | 3,786–3,832 | +3.4~4.7% |
| 256K B | 66.1s | 3,920 | 87.3 | 同上 | +2.3~3.5% |

结论：崩溃修复，union 可以安全默认开启；32K 有 ~8% 收益，256K 只有 ~3–5%。
原因推断：长上下文下相邻行的 block 重叠下降，并集接近单行的 2×，masked
dot 的无效 MAC 也接近 2×，把 kernel 的 1.56× 优势吃掉。256K 仍是 ~3.95K，
离 5K 目标有距离；QSA 只占 prefill 约 23%，单靠这一项到不了 5K。

## 下一步

1. Triton union-build 替换 torch build（现在 0.97ms；目标 <0.5ms）。
2. 低重叠回退：按 tile 的 `ulen / (R*TOPK)` 决定走 union 还是 per-row
   split-K，避免长上下文做 2× 无效 MAC。
3. 启动时对 union kernel 做 JIT warmup，消掉首请求 ~11% 的编译尖峰。
4. 256K 要冲 5K，需要动 MoE/GDN/indexer（QSA 只占 ~23%）。
5. 复测 1M 全窗口（物理页号会超过 193，修复后的 int64 路径需要一次
   1M 验证）。

## 复现

```bash
# 需要停服务、HBM 归零
~/vllm033/bin/python scripts/bench_qsa_tile_union.py
```
