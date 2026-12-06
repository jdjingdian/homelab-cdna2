# 2026-12-06 Qwen4-35B-A3B W8A8 — QSA indexer max_model_len 修复

## 环境

| 项 | 值 |
|---|---|
| GPU | AMD Instinct MI210，`gfx90a`，64GB HBM，200W |
| 主机 | Ubuntu 24.04，24 vCPU，62GB 可用 RAM |
| 运行时 | vLLM `0.33.0rc1.dev229+g3966924d5.rocm72`，torch `2.13.0+git733fca1` |
| ROCm | 系统 7.2.4 |
| 模型 | `local-Qwen4-35B-A3B-W8A8-INT8`（experts int8，PLE FP8 pinned host） |
| 服务 | `--max-model-len 1048576 --max-num-seqs 1 --max-num-batched-tokens 8192 --gpu-memory-utilization 0.95`；KV 1,139,620；无 MTP |
| 客户端 | 同机 HTTP，stream=true，temperature 0，ignore_eos |

## 根因

`vllm/models/qwen4_exp/amd/ops/qsa.py::qsa_select_paged_tokens`：

```python
columns = page_table.shape[1] * k_cache.shape[1]   # ≈ max_model_len / compress_ratio
```

`columns` 同时决定：

- `_qsa_mqa_paged_kernel` 的 grid：`(rows, cdiv(columns, 32))`；
- fp32 `logits` 的宽度。

但每一行实际只需要

```python
visible = min((query_position + 1) // compress_ratio, sequence_length // compress_ratio)
```

列。页表宽度由 `max_model_len` 分配，因此 1M 档下即使 32K prompt 也按
262,144 列（1M / compress_ratio 4）打分。QSA 的稀疏 attention kernel 本身
按 token 数选择 tile，不是瓶颈。

`compress_ratio=4`、`indexer_budget=2048`（top-k 2048 token → 512 compressed
blocks）来自模型 `text_config`。

## 补丁

`qsa_mqa_paged` 已有 `num_columns` 参数，只是 AMD indexer 没有传。最小改动：

`vllm/models/qwen4_exp/amd/ops/qsa.py`

```python
def qsa_select_paged_tokens(
    ...
    out: torch.Tensor | None = None,
    num_columns: int | None = None,
) -> torch.Tensor:
    ...
    capacity = page_table.shape[1] * k_cache.shape[1]
    block_topk = max(1, token_topk // compress_ratio)
    if num_columns is None:
        columns = capacity
    else:
        columns = max(int(num_columns), block_topk)
        columns = min((columns + 127) // 128 * 128, capacity)
    ...
    logits, visible_blocks = qsa_mqa_paged(
        ..., compress_ratio, num_columns=columns,
    )
```

`vllm/models/qwen4_exp/amd/indexer_qsa.py::QSAIndexer._select`

```python
num_columns = max(
    1, -(-int(metadata.max_seq_len) // max(self.compress_ratio, 1))
)
return qsa_select_paged_tokens(..., out, num_columns=num_columns)
```

`metadata.max_seq_len` 随 chunked prefill 逐 chunk 增长（chunk 1 为 8,192，
最后一个 chunk 为完整 prompt 长度），所以长 prompt 的 indexer 成本从
“每 chunk 都按满容量”变为“随进度增长”。

- 备份：`*.bak.202612061140`（两个文件）。
- 只改 venv；重建 venv / 升级 vLLM 会丢失。

## 结果（同一 1M profile，单流，无 MTP）

| 场景 | 修复前 | 修复后 |
|---|---:|---:|
| 32K prefill（32,657 token，32 输出） | ~1,300（冷/热/第三次均 ~25s） | **4,545 冷 / 5,837 热** |
| 32K decode | — | 80.8 |
| 256K prefill（259K token，16 输出） | 1,218（TTFT 212.8s） | **3,733 / 3,752 / 3,756 / 3,776（TTFT ~69s）** |
| 256K decode | 77.8 | 75.3–86.3（输出 token 少，噪声大） |

对比原 256K 吞吐档：chunk 8192 → 2,542，chunk 32768 → 2,957。修复后单个
1M profile 的 256K prefill 已超过两者，双 profile 不再必要。

decode 几乎不随上下文变化（32K 80.8、256K ~75–86），说明剩余 decode 瓶颈在
MoE/GDN/kernel launch，而不是 indexer。

## 1M 全窗口

`/home/magicdian/bench_qwen4_ctx.py 1040000 <nonce> 8 1040000`：prompt
1,038,376 token，超过原 `bench_256k.py` 的 262,100 硬截断。

| prompt | TTFT | prefill | decode |
|---:|---:|---:|---:|
| 1,038,376 | 598.91s | **1,733.8 tok/s** | 84.91 |

1M 窗口在修复后仍可用（KV 1,139,620，命中 1.09×）。修复前 1M 档的 256K prompt
是 1,218 tok/s，按“每 chunk 都按满容量打分”外推，1M prompt 也会在同一量级；
修复后 indexer 随 chunk 进度增长，1M 的实际速率约为该基线的 1.4–1.7×。
decode 84.9 与 32K/256K 基本一致，再次说明 decode 不受上下文长度限制。

## 32K prefill 的 kernel 分布（torch profiler，24 iterations）

用 vLLM 自带的 torch profiler（`--profiler-config` + `/start_profile`、`/stop_profile`），
在 EngineCore 内抓一次热 32K 请求（32,654 token，8 输出）。总 GPU kernel 5.61s，
wall 5.87s：

| kernel | 占比 | calls | avg |
|---|---:|---:|---:|
| `_qsa_sparse_paged_gqa_splitk_kernel` | 23.1% | 130 | 10.0 ms |
| `fused_moe_kernel` | 21.1% | 1,040 | 1.14 ms |
| `Cijk_*` BF16 GEMM（qkv/o/shared expert 等） | ~22% | ~1,200 | 0.4–1.4 ms |
| `_qsa_mqa_paged_kernel`（indexer 打分） | 8.8% | 150 | 3.3 ms |
| `_hc_combine_norm_kernel` + `_hc_gate_mix_kernel` | 4.9% | 2,080 | 0.1–0.2 ms |
| GDN（delta_h/o/cumsum/conv/w_u） | ~8% | — | — |

读法：QSA（sparse 23% + indexer 9%）≈32%，MoE + dense GEMM ≈43%，GDN ≈8%。
indexer 修复后仍占 9%，是第二大单项；sparse attention 是最大单项。

> 注意：早先用 rocprofv3 CSV 做 gap 分段时，把**模型加载段**的
> `FillFunctor<int>`（memset）算进了 prefill，得到“73% 是 fill”的错误结论。
> torch profiler 的逐 kernel 归因显示 int fill 只有 1–2 个 block（scalar/小 buffer），
> 不是瓶颈。不要再按那条线索优化。

下一步（按投入产出）：

1. **QSA sparse attention**（23%）：当前 prefill 走 `BLOCK_M=8`（group_size=8）。
   `tl.dot(8×128, 128×64)` 对 MFMA 的 M 维不友好；评估按两行合并到 M=16、
   BLOCK_N=128、warps/stages、split-k 的 autotune。
2. **dense int8**（22% BF16 GEMM）：非 expert 权重 BF16→int8，既提速又释放
   ~5–10GB HBM，可为 1M + chunk 32768 腾容量。
3. **MoE（21%）**：MI210 的 `E=256,N=512` 配置继续 autotune（BLOCK_M/N/K、
   warps、stages）针对 chunk 8192/32768 形状。
4. **indexer（9%）**：`--indexer-kv-dtype fp8` 减半 key 带宽；gfx90a 无 FP8 ALU，
   但 kernel 本来就把 key upcast 到 fp32 做点积，带宽收益可能仍成立，需实测。
5. decode（75–85 tok/s，与上下文无关）：从 decode step 的 trace 看 MoE/GDN/hc
   的 launch 与延迟；cudagraph 已开启。

## 复现

```bash
export LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib64 \
  ROCM_PATH=/opt/rocm HIP_PATH=/opt/rocm
# 256K
~/vllm033/bin/python /home/magicdian/bench_256k.py 260000 "n-$(date +%s)" 16
# 32K
~/vllm033/bin/python /home/magicdian/bench_256k.py 32768 "n-$(date +%s)" 32
# >256K
~/vllm033/bin/python /home/magicdian/bench_qwen4_ctx.py 1040000 "n-$(date +%s)" 8 1040000
```

## 回滚

```bash
cd /home/magicdian/vllm033/lib/python3.12/site-packages
cp vllm/models/qwen4_exp/amd/ops/qsa.py.bak.202612061140 \
   vllm/models/qwen4_exp/amd/ops/qsa.py
cp vllm/models/qwen4_exp/amd/indexer_qsa.py.bak.202612061140 \
   vllm/models/qwen4_exp/amd/indexer_qsa.py
```

重启服务后生效。

## 测量边界

- 单请求、`max-num-seqs 1`；多并发未测。
- decode 只统计 8–64 个输出 token，样本短。
- prompt 是重复文本，不是自然文档。
- 功耗墙 200W，未逐次记录功耗/温度。
- 首次请求仍有 Triton JIT；表中热请求为准。
