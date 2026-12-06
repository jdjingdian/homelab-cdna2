# 160W 夜间档 + 256K 剩余瓶颈（2026-12-07）

## 功耗档

夜间为了降噪，把 GPU power cap 从 200W 降到 160W：

```bash
sudo rocm-smi --setpoweroverdrive 160
# 验证：Max Graphics Package Power (W): 160.0
```

实测代价（同一 1M profile、chunk 8192、0.95、union + indexer GEMM）：

| 场景 | 200W | 160W | 变化 |
|---|---:|---:|---:|
| 32K 热 prefill | 6,906 | **5,707** | −17.4% |
| 32K decode | 88.9 | 85.6 | −3.7% |
| 256K prefill | 5,693 | **4,611** | −19.0% |
| 256K TTFT | 45.5s | **56.2s** | +23.5% |
| 256K decode | 86.9–87.0 | 79.0 | −9% |

满载温度：edge 79 / junction 83 / memory 89°C（160W 下仍偏高，风扇转速
读不到）。后续优化以 160W 为准，括号里给 200W 估算。

## 160W late-window profile（indexer 修复后）

方法同前：256K 跑到约 190K token 后抓 6 个 chunk，GPU busy 10.97s、
16,710 个 kernel。按 kernel 归并：

| 组件 | 时间 | 占比 |
|---|---:|---:|
| dense BF16 GEMM（`Cijk_*`） | 2,774 ms | **25.3%** |
| QSA tile-union | 2,006 ms | **18.3%** |
| fused MoE（int8） | 1,857 ms | **17.0%** |
| QSA indexer GEMM | 1,731 ms | **15.8%** |
| GDN 组合 | 736 ms | 6.7% |
| hyperconnection | 473 ms | 4.3% |
| top-k（`topKPerRowDecode<512>`） | 399 ms | 3.6% |
| 其它（elementwise/copy/norm） | 778 ms | 7.1% |
| int8 quant + qsa prepare/expand | 110 ms | 1.0% |

注意：`analyze_torch_trace.py` 的 `gemm` 组会把 `_qsa_indexer_gemm_kernel`
也算进去（41.2% 里含 15.8% indexer），上表已拆开。profiler 会放大调用次数多
的小 kernel，占比是近似值。

## 各组件效率（粗算）

| 组件 | 有效吞吐 | 峰值占比 | 判断 |
|---|---:|---:|---|
| indexer GEMM | ~14–17 TFLOPS | ~10–12% | **paged K gather** 把微基准的 68 TFLOPS 打到 1/4 |
| union | ~3.7 TFLOPS | ~2.5% | 128 次串行迭代、M=16，延迟受限 |
| MoE | ~16 TFLOPS int8 | ~11% | grouped GEMM 的 tile/调度效率低 |
| dense Cijk | ~48 TFLOPS | ~33% | 大量中等 GEMM，Tensile 还有空间 |

## 按投入产出排序的下一步

1. **indexer K 连续化（最推荐）**：每层每 chunk 把可见的压缩 K（≤65K×128×2B
   ≈ 16MB）gather 成连续 buffer，再跑 dense GEMM。拷贝 ~0.1ms/层，换来
   indexer 从 15.8% 降到 ~5%，整体 **+10~11%**。低风险，纯性能，不改选择。
2. **union 长上下文重调 + split-K**：现在 18.3%，每层每 chunk 33.4ms，
   3.7 TFLOPS。试 BN=64/128、warps=4/8、R=2/4；更彻底的是把并集按列
   切 2–4 个 split，partial output + LSE merge（和原 kernel 一样）。
   预期 1.5–2.5× → **+6~11%**。
3. **MoE grouped GEMM**：17.0%，16 TFLOPS。当前 8192 entry 已被最近邻命中，
   但仍是 M≈230/专家的 grouped GEMM；试 128×128 tile、persistent CTA、
   按专家排序的 tile 调度。预期 1.5× → **+5~6%**。
4. **dense GEMM 融合/调优**：25.3%，48 TFLOPS。下一步先用带 shape 的
   profiler 找出最差的几个 M/N/K；候选是 QKV+RoPE 融合、MLP 激活融合、
   Tensile solution 选择。预期 1.2–1.3× → **+4~6%**。
5. **GDN/hc/topk 融合**：14.6%，很多小 kernel。GDN chunk pipeline 合并、
   hyperconnection 的 norm/gate/silu 合并；预期 1.2× → **+2~3%**。
6. **chunk 16384/32768**：低投入试验。更大的 M 会提升 GEMM/MoE 效率、减少
   union/indexer 的调用次数；代价是激活内存（8192 时 1.2GiB，32768 可能
   ~4.8GiB）和 KV 容量。之前 256K-max 档 chunk 32768 比 8192 快 16%，
   值得在 1M 档 + 160W 重测。预期 **+5~8%**，风险是 KV 缩水。

## 发散想法（高风险/高上限）

- **跨层共享 indexer**：10 个 QSA 层的 top-k 选择可能高度相关；先测层间
  top-512 重合度，如果 >70%，可以每 2–4 层算一次 indexer，省 50–75% 的
  15.8% → 整体 +8~12%。需要质量 A/B。
- **两级 top-k**：先对列分组（如 16 列）用 pooled key 粗排，再在候选组内
  精排；O(L·k) 级别，省 indexer 的 2–4×。需要验证召回率。
- **key-stationary 紧凑 partial output**（Neon 的 NSA 做法）：按 block 遍历，
  只对选中它的行做 dot，写 int8+scale 的 partial，最后 merge。能消掉 union
  的 ~2× 无效 MAC，同时改善 K/V 复用；比 split-K 更彻底，但实现量大。
- **每层 megakernel**：RMSNorm + QKV + RoPE + attention + O + residual 融合
  成一个 cooperative kernel（Neon SM120 的做法）。gfx90a 没有 Triton 的
  grid sync，需要手写 HIP/汇编，风险高。
- **dense int8 的 CK/hipBLASLt 版本**：之前 Triton int8 Linear 是负结果；
  CK 的 int8 GEMM 在 gfx90a 可能与 bf16 打平，但权重带宽减半，值得用
  大 projection 单独试。
- **prefill 固定 shape 的 CUDA graph**：chunk 只有几种尺寸（7392/676 等），
  可以按 shape capture；但 launch 开销不是主项（kernel 平均 0.65ms），
  预期 <5%。
- **多流重叠**：indexer（下一层/下一 chunk）与 attention/MoE 有依赖，
  可重叠的空间有限；但 PLE/embedding 与 MoE 可以试。

## 8K / 10K 的可行性

以 160W 的 4.61K 为基线：

- **8K = +73%**。上面 1–5 全做完大约 +25–35% → **5.8–6.2K**。要到 8K 还
  需要跨层共享 indexer、两级 top-k 或 megakernel 这类算法级改动，且质量
  风险要单独验证。**160W 下 8K 不现实，近期目标是 5.5–6K。**
- **10K = +117%**，160W 下没有可行路径。

以 200W 的 5.69K 为基线：

- **8K = +41%**。1–3 做完约 +20–25% → 6.8–7.1K；再加 chunk 16384 和
  union split-K，**8K 有机会，但需要 2–3 轮且每轮都兑现**。
- **10K = +76%**，需要近 2× 全面提速；dense GEMM/MoE 要跑到 60%+ 峰值，
  在 Cijk/Triton 这套栈上不现实。RTX PRO 6000 的 19–26K 是 FP8 + 更快
  tensor core + 成熟 kernel，不能直接对照。

## 复现

```bash
# 160W 档
sudo rocm-smi --setpoweroverdrive 160
# profile（需 --profiler-config）
curl -X POST localhost:8000/start_profile \
  -H 'Content-Type: application/json' \
  -d '{"delay_iterations":25,"max_iterations":6}'
# ... 跑 256K ...
curl -X POST localhost:8000/stop_profile
python3 scripts/analyze_torch_trace.py <trace.json.gz>
```
