# 2026-12-06 Qwen4-35B-A3B W8A8 — prefill kernel 配置调优

## 环境

| 项 | 值 |
|---|---|
| GPU | AMD Instinct MI210，`gfx90a`，64GB HBM，200W |
| 运行时 | vLLM `0.33.0rc1.dev229+g3966924d5.rocm72`，torch `2.13.0+git733fca1` |
| 模型 | `local-Qwen4-35B-A3B-W8A8-INT8`（experts int8 per-channel + 动态 per-token int8 激活） |
| 服务 | `max-model-len 1048576` / `chunk 8192` / `gpu-memory-utilization 0.95`，KV 1,139,620 |

## 结果汇总

| 实验 | 结果 | 结论 |
|---|---|---|
| QSA sparse attention 参数扫描（15 组） | 当前 `BLOCK_M=8,N=64,w=2,s=1` = 21.2ms 最优 | 无空间 |
| `--moe-backend humming` | 初始化失败：kernel does not support current device rocm | 不可用 |
| `VLLM_ROCM_USE_AITER=1` | 32K 5,838 vs 5,837，KV -8,372 | 无收益，回退 |
| MoE 8192 配置 | MoE kernel 6.87ms vs 7.85ms（-12.5%） | **采用** |

端到端（单流，无 MTP）：

| 场景 | 调优前 | 调优后 |
|---|---:|---:|
| 32K prefill | 5,837 | **5,918 / 5,959** |
| 256K prefill | 3,733–3,776 | **3,786 / 3,832** |
| 32K decode | 83.3 | 81.4 |
| 256K decode | 75–79 | 79.4 |

## 1. QSA sparse attention（占 prefill 23%）

离线微基准 `scripts/bench_qsa_sparse_triton.py`：真实形状（8192 token、
16 query heads、2 kv heads、group=8、TOPK=2051、head_dim=128、page=264），
扫 `BLOCK_M`、`BLOCK_N`、`num_warps`、`num_stages` 共 15 组。

```text
21.245 ms  M=8  N=64  warps=2 stages=1   <- 当前
22.816 ms  M=8  N=64  warps=4 stages=1
23.678 ms  M=8  N=128 warps=4 stages=1
26.572 ms  M=16 N=64  warps=4 stages=1
61.625 ms  M=8  N=32  warps=2 stages=1
```

`BLOCK_M=16`（试图补足 MFMA 的 M 维）没有帮助：group_size=8，补到 16
有一半是掩码，FLOPs 翻倍。BLOCK_N=128/stages=2 超 LDS（67,584 > 65,536）。
结论：当前 kernel 在参数层面已到顶；QSA 的 8% MFMA 效率是 M=8 和 gather
访存的结构性限制。

## 2. Humming MoE

`--moe-backend humming` 被 oracle 拒绝：

```text
ValueError: Int8 MoE backend HUMMING does not support the deployment
configuration since kernel does not support current device rocm.
```

`HUMMING` 是 PRO 6000 配方常用的 W8A16 后端，但当前 vLLM 版本不支持 ROCm。

## 3. AITER

`VLLM_ROCM_USE_AITER=1` 启动成功，但仍选择 TRITON int8 MoE；32K prefill
5,838 vs 基线 5,837，decode 81.1 vs 83.3（噪声），KV 1,131,248（少 8,372）。
无收益，回退到 `VLLM_ROCM_USE_AITER=0`。

## 4. MoE 8192 配置（占 prefill 21%）

内置 `configs/E=256,N=512,device_name=AMD_Instinct_MI210.json` 的 key 只到
4096；chunk 8192 的 M=8192 会回退到最近的 4096 配置
（`M=128,N=128,K=64,G=8,w=8,s=2`）。

用合成 int8 MoE 微基准（`scripts/bench_moe_int8_sweep.py`，真实形状
E=256,N=512,K=2048,topk=8,M=8192，per-channel 权重 + 动态 per-token 激活）
扫描 13 组：

```text
6.873 ms  M64 N64 K128 GROUP=1 w4 s2 kpack2   <- 新
6.913 ms  M64 N64 K128 GROUP=8 s1
6.946 ms  M64 N64 K128 GROUP=8
7.850 ms  M128 N128 K64 GROUP=8 (原 4096 配置)
8.607 ms  M256 N128 K64
```

采用 `BLOCK_SIZE_M=64, BLOCK_SIZE_N=64, BLOCK_SIZE_K=128, GROUP_SIZE_M=1,
num_warps=4, num_stages=2, kpack=2`，作为 `8192` entry。

部署方式（不改 site-packages）：

```bash
mkdir -p /home/magicdian/moe-tuned
cp vllm/model_executor/layers/fused_moe/configs/E=256,N=512,device_name=AMD_Instinct_MI210.json \
   /home/magicdian/moe-tuned/
# 在副本里加 "8192": {...}
export VLLM_TUNED_CONFIG_FOLDER=/home/magicdian/moe-tuned
```

仓库副本：[scripts/moe-tuned-E256-N512-MI210.json](../scripts/moe-tuned-E256-N512-MI210.json)。

decode（M=1）也扫了 11 组，全部在 0.371–0.377ms，没有收益，保留原 entry。

## 复现命令

```bash
export LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib64 ROCM_PATH=/opt/rocm HIP_PATH=/opt/rocm
# 微基准（需要先停服务，HBM 归零）
~/vllm033/bin/python scripts/bench_moe_int8_sweep.py
~/vllm033/bin/python scripts/bench_qsa_sparse_triton.py
# 端到端
~/vllm033/bin/python /home/magicdian/bench_256k.py 32768 "n-$(date +%s)" 32
~/vllm033/bin/python /home/magicdian/bench_256k.py 260000 "n-$(date +%s)" 16
```

## 测量边界

- 微基准用随机 topk 路由，真实路由的专家分布/locality 可能不同；
  端到端数字才是最终依据。
- 端到端 decode 只统计 16–32 个输出 token，噪声约 ±2%。
- 单请求、`max-num-seqs 1`；多并发未测。
- 首次请求仍有 Triton JIT。

## 下一步

参数级调优已到顶。要到 32K 8K tok/s，剩余只有：

1. **dense int8**：22% 的 BF16 GEMM（qkv/o、shared expert、hyperconnection）
   转 int8，同时释放 ~5–10GB HBM；需要新 checkpoint 变体和质量 A/B。
2. **QSA 结构性改写**：M=8 的 MFMA 浪费无法用 tile 参数修复。
3. 256K 的 5K 目标仍受 indexer O(n²) 限制，见
   [2026-12-06-qwen4-qsa-indexer-fix.md](2026-12-06-qwen4-qsa-indexer-fix.md)。
