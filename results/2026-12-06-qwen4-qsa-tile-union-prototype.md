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

## 复现

```bash
# 需要停服务、HBM 归零
~/vllm033/bin/python scripts/bench_qsa_tile_union.py
```
