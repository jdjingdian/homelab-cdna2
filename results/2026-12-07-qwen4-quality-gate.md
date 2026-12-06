# Qwen4 QSA 质量门（2026-12-07）

## 结论

- **indexer 分块 GEMM：质量安全，默认开启。** 真实 256K 输入上 top-512
  重合 **99.971%**、logits maxerr **3.8e-6**；indexer-only 的 32K greedy
  输出与 baseline **逐字一致**。
- **tile-union：发现并修复两个真 bug。** 修复后真实输入的 attention maxerr
  **0.0156（约 2 个 bf16 ulp）**、mean 3.4e-5，属于数值等价；但 greedy 在
  低置信首 token 上仍可能给出不同但同样合理的续写。按“可接受数值等价”
  保留，逐字一致模式用 `VLLM_QSA_UNION=0`。
- 之前 union 输出“完全无关的垃圾文本”不是数值差异，是 bug；已修。

## indexer：真实数据对比

在 256K 请求里 dump 一次真实 indexer 输入（layer 末段 chunk，
`q=(7392,4,128)`、`k_cache=(1089,264,1,128)`、`columns=61,056`），取最后
512 行跑原 kernel 和新 GEMM：

| 指标 | 结果 |
|---|---|
| visible / mask | 完全一致 |
| logits maxerr | **3.8e-6** |
| top-512 平均重合 | **0.99971** |
| 有 flip 的行 | 37 / 512 |
| flip 条目 | 76 / 262,144（0.029%） |
| flip 处边界 score gap | 6.1e-5 ~ 4.7e-4（near-tie） |

端到端：同一 31.8K prompt（`qa32a`），indexer-only 与 baseline 的输出
**完全相同**（`1. SR-IOV is a PCIe standard...`）。所以 indexer 的少量
near-tie flip 没有改变 greedy 结果。

## tile-union：两个 bug 与修复

### Bug 1：输出 stride 用错（会写坏输出）

`qsa.py` 里：

```python
query = q.view(num_tokens, num_heads, head_dim)   # q 是 fused qkv 的切片
attn_output = torch.empty_like(query)             # 非 dense → contiguous
```

真实 stride：`query=(5120,256,1)`（qkv 行宽 5120），
`attn_output=(4096,256,1)`。union kernel 之前把 **q 的 stride 同时用于
out 的 store**，于是按 5120 写进 4096 行距的 tensor：越界/错位，输出大面积
未写或互相覆盖，模型输出变成无关文本。

修复：kernel 增加独立的 `so_row/so_head`，host 传 `out.stride(0/1)`。
验证：`q` stride 5120、out 分别 contiguous（4096）和 strided（5120），
union vs 原 kernel maxerr 均为 **0.00098**。

### Bug 2：前 2048 token 的 top-k 布局不同

对 position < 2048 的行，`complete_blocks < 512`，`expand` 输出里
**block、tail、padding 混在前 2048 列**；union 的
`logical_indices[:, 0:2048:4] // 4` 假设前 2048 列是 512 个完整 block，
因此会漏掉这些行自己的 tail、并读到 padding block。第一个 chunk 的
前 2048 行被算错，错误的 hidden state 又写进 KV，污染后续所有 token 的
attention。

修复：union gate 增加 `chunk_start >= 2048`（`chunk_start =
max_seq_len - num_tokens`）。第一个 chunk 回退原 kernel；后续 chunk 正常。
代价：32K 少 1/4 的 chunk 用 union，256K 只少 1/35。

### 修复后的真实输入检查

在服务里加了一次性检查（`VLLM_QSA_UNION_CHECK=1`）：union 跑完后用同一批
q/k/v/indices 再跑原 kernel，比较输出：

```text
[qsa-union-check] t=7392 chunk_start=7392 max=0.015625 mean=3.43821e-05
```

max 0.0156 ≈ 2 个 bf16 ulp（参考输出量级 ~1），mean 3.4e-5。用真实
2112 行 top-k dump 做的离线对比是 **0.00098（1 ulp）**。差异来自 online
softmax 的归约顺序，不是 token 集不同。

端到端：修复后 32K 输出是合理的 `"2020-03-10 lpa: SR-IOV ..."` /
`" SR-IOV ..."`，不再是垃圾；但和 baseline 的首 token 可能不同（baseline
首 token 置信度也只有 -1.7 左右），属于低置信 near-tie 的 greedy 分歧。

## 性能（160W，修复后）

| 配置 | 32K 热 | 256K |
|---|---:|---:|
| indexer only（union=0） | 5,191 | 3,687 |
| union + indexer | **5,400** | **4,253**（背靠背 256K 3.9–4.3K，受 HBM 温度影响） |

union 在 256K 仍有约 **+15%**（32K 约 +4%，因第一个 chunk 回退）。
内存温度在连续长请求后到 87–90°C，背靠背测量波动约 ±8%。

## 决策

- **默认**：indexer GEMM 开；union 代码默认关（`VLLM_QSA_UNION=0` 安全），
  部署命令显式 `VLLM_QSA_UNION=1` 使用（用户已接受数值等价）。
- **要求逐字一致**：`VLLM_QSA_UNION=0`，代价 256K 约 −15%。
- 质量证据：indexer 在真实数据 + 端到端均无损；union 为 2 ulp 数值等价，
  可能改变低置信 greedy 续写。
- 下一步：indexer K 连续化（对当前 scorer 是 bit-exact，不引入新质量风险）。

## 复现

```bash
# indexer 真实输入对比（服务在跑也能跑，约 500MB）
~/vllm033/bin/python scripts/compare_indexer_dump.py
# 端到端 greedy A/B
~/vllm033/bin/python scripts/quality_ab.py 32768 qa32a 32
~/vllm033/bin/python scripts/quality_logprob.py 32768 lpa
```
