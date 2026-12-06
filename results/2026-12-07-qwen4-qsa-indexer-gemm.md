# Qwen4 QSA indexer 分块 GEMM（2026-12-07）

## 结论

256K prefill 从 **3.92–3.96K 提到 5.67–5.69K tok/s（+44%）**，首次越过 5K
目标；TTFT 从 ~65.4s 降到 **45.5s**。32K 热请求 **6.91K（+7.9%）**。decode
不变（86.9–88.6）。改动只在 indexer 的 prefill 打分：把「一行一个 program」
改成「BLOCK_M 行共享一个 K tile + `tl.dot`」。

## 256K 尾段 profile：indexer 占一半

方法：torch profiler（`--profiler-config`），256K prompt 跑到约 190K token 后
`/start_profile`（`delay_iterations=25, max_iterations=6`），统计 6 个
late chunk 的 GPU kernel 时间，共 13.6s：

| 组 | 占比 | 说明 |
|---|---:|---|
| **QSA indexer** | **49.9%** | `_qsa_mqa_paged_kernel`，6,778ms |
| dense GEMM | 15.3% | BF16 Cijk |
| QSA tile-union | 10.2% | `_union_attn_kernel` |
| MoE | 9.9% | `fused_moe_kernel` |
| other | 4.6% | |
| GDN | 4.0% | |
| hyperconnection | 3.0% | |
| top-k | 2.0% | `topKPerRowDecode<512>` |
| int8 | 0.3% | per-token quant |

根因：原 `_qsa_mqa_paged_kernel` 的 grid 是
`(q.shape[0], cdiv(columns, 32))`，即 **一行 query、32 列一个 program**。
每个 program 重新加载 32 个压缩 key；4 个 indexer head 又各自重读同一份 K。
在 rows=7392、columns≈60K 的 late chunk，单层单 chunk 的 K 读放大约
`7392 × 60K × 128 × 2B × 4 ≈ 454GB`，完全被 L2/HBM 带宽卡住。它是 decode
形态的 MQA kernel，直接拿来跑 prefill。

## 新 kernel

`patches/qsa_indexer_gemm.py`（venv: `ops/qsa_indexer_gemm.py`）：

- grid `(cdiv(rows, BLOCK_M), cdiv(columns, BLOCK_N))`；
- 一个 K tile（`BLOCK_D × BLOCK_N`）服务 **BLOCK_M 行 × 4 个 head**；
- 4 个 head 分别 `tl.dot(q_h, k)`，`relu` 后累加，最后除 `score_divisor`；
- 保持原来的 `visible`（query position / sequence length / compress_ratio）
  掩码和 `-inf` 语义；
- `physical_page * stride` 用 int64（和 attention kernel 同一条经验）；
- 参数：**BLOCK_M=32, BLOCK_N=128, num_warps=4**。

gate（`qsa_mqa_paged` 内）：

```python
VLLM_QSA_INDEXER_GEMM != "0"
num_tokens >= 256
q.dtype == bf16 and k_cache.dtype == bf16
page_table.shape[0] == 1        # 单请求，所有行共享一个页表行
head_dim <= 128
```

不满足时（decode、多请求、fp8 indexer）自动回退原 kernel。
`VLLM_QSA_INDEXER_GEMM_DEBUG=1` 会打一次实际命中的 shape。

## 正确性

离线对比原 kernel（合成 bf16 q/K、真实 page/visibility 语义）：

| shape | mask / visible | logits maxerr | top-512 完全一致 |
|---|---|---:|---:|
| 512 × 62K（uniform） | 一致 | <5e-5 | 1.000 |
| 512 × 62K（ramp visible） | 一致 | <5e-5 | 1.000 |
| 7392 × 4K | 一致 | <5e-5 | 1.000 |
| 2048 × 16K | 一致 | <5e-5 | 1.000 |

端到端 32K/256K 无 fault；decode 走原 kernel，性能不变。

## 微基准（单次调用）

| shape | 原 kernel | BM32/BN128/w4 | 加速 |
|---|---:|---:|---:|
| 512 × 62K | 7.87 ms | **0.49 ms** | **16.2×** |
| 7392 × 4K | 7.48 ms | 0.55 ms | 13.5× |
| 2048 × 16K | 8.12 ms | 0.56 ms | 14.4× |

BM/BN 扫描：32/64/w4 = 5.4×，64/64/w8 = 8.2×，64/128/w8 = 15.2×，
32/128/w4 = **16.2×**。

## 端到端（1M profile、chunk 8192、0.95、MoE 8192、8 输出）

| 场景 | 基线（无 union） | 仅 union | +indexer GEMM | 对基线 |
|---|---:|---:|---:|---:|
| 32K 冷 | — | 5,694 | 4,214 | 含新 kernel JIT |
| 32K 热 | 5,918–5,959 | 6,400 | **6,906** | **+15.9~16.7%** |
| 256K A | 3,786–3,832 | 3,963 | **5,675** | **+48.1~49.9%** |
| 256K B | 同上 | 3,920 | **5,693** | **+48.6~50.4%** |
| 256K decode | — | 86.5–87.3 | 86.9–87.0 | 不变 |
| 256K TTFT | ~67.6s | 65.4s | **45.5s** | −33% |
| 1M（1,028,164） | 1,733.8 | — | **4,024.6** | **+132%** |

1M 的 TTFT 255.5s（原 598.9s），decode 92.1。

### 1M 的 gate 修正

1M late chunk 的 `columns` 约 257K，128MB logits 工作区会把一次 indexer 调用
切成约 **130 行**（`128MB / (columns*4)`）。最初 gate 是 `rows >= 256`，
于是 1M 的后半段全部回退到旧 kernel（第一次 1M 跑了 6 分钟还没完，日志里还
出现 `_qsa_mqa_paged_kernel` 的 JIT）。把 gate 降到 **`rows >= 32`** 后，
1M 正常命中；32/256K 的行切片本来就 ≥256，不受影响。当前只剩 decode
（1 行）会编译/使用旧 kernel。

32K 冷请求仍有明显 JIT 尖峰（4.2K vs 6.9K），是下一个要处理的启动预热项。

## 下一步

1. 启动预热：union + indexer GEMM 的 JIT 预热（首请求冷启动 +39%；decode
   的旧 kernel 也会在首个 decode 步 JIT）。
2. 下一瓶颈：dense BF16 GEMM ~15%、union ~10%、MoE ~10%；256K 若要继续
   冲 6–7K，需要动 MoE/GEMM 或把 top-k 融进 scorer。
3. 多请求场景的 tiled indexer（按 request 分段），现在是单请求 gate。

## 复现

```bash
# 停服务后（约 130MB 工作集，服务在跑也能跑）
~/vllm033/bin/python scripts/bench_qsa_indexer_gemm.py 512 62000
~/vllm033/bin/python scripts/bench_qsa_indexer_gemm.py 512 62000 ramp
```
