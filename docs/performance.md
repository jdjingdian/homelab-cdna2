# 性能

本文记录 Qwen4-35B-A3B 在单张 MI210 上的实测数据。所有数字来自单卡、单请求；多并发和完整 1M 还没有测。

## 测试环境

| 项 | 值 |
|---|---|
| GPU | MI210，`gfx90a`，64GB HBM，200W |
| 主机 | Ubuntu 24.04，24 vCPU，62GB 可用 RAM |
| 运行时 | vLLM 0.33.0rc1.dev229+rocm72，torch 2.13.0+git733fca1；系统 ROCm 7.2.4（`rocprofiler-sdk` / `rocprof-compute` / `hsa-amd-aqlprofile` 已安装） |
| 模型 | `local-Qwen4-35B-A3B-W8A8-INT8`（int8 experts，FP8 PLE，BF16 其余） |
| 服务参数 | `--max-model-len 262144 --max-num-seqs 1 --gpu-memory-utilization 0.92`，cudagraph，`--language-model-only` |
| 客户端 | 同一台 VM，本地 HTTP，stream=true |
| 输入 | 约 259K token 的重复文本，prompt token 数由同一 tokenizer 统计 |
| 输出 | 16 token，`ignore_eos=true` |

`--max-num-seqs 1` 是 256K 基线的一部分，用来限制每个序列的 GDN/mamba state 显存。多并发需要另测。

## 256K 结果

| 场景 | TTFT | prefill | decode | 说明 |
|---|---:|---:|---:|---|
| 冷启动 | 108.3 s | 2,393 tok/s | 73.8 tok/s | 首次 259K 请求，QSA/fused_moe 有 Triton JIT |
| 热请求 | 101.9 s | 2,542 tok/s | 83.5 tok/s | 不同 nonce，JIT 已完成 |
| 前缀缓存命中 | 0.81 s | — | 87.7 tok/s | 相同 prompt，KV 直接复用 |

冷启动到热请求的差约 6%，来自 Triton JIT 编译。日志里能看到两条：

```text
Triton kernel JIT compilation during inference: _qsa_sparse_paged_gqa_splitk_kernel
Triton kernel JIT compilation during inference: fused_moe_kernel
```

前缀缓存命中时 TTFT 0.81 s，说明 vLLM 的 prefix caching 对重复的长文档有效。这个 0.81 s 不是 prefill 性能。

## max_model_len 的影响（2026-12-06 优化轮）

同一 259K token prompt、16 输出 token，单流、无 MTP：

| `--max-model-len` | `--max-num-batched-tokens` | `--gpu-memory-utilization` | KV 池 | TTFT | prefill | decode |
|---:|---:|---:|---:|---:|---:|---:|
| 262,144 | 8192 | 0.92 | 1,046,543 | 101.9s | **2,542** | 83.5 |
| 262,144 | 32768 | 0.92 | 705,147 | 87.6s | **2,957** | 79.0 |
| 1,048,576 | 8192 | 0.95 | 1,138,573 | 212.8s | **1,218** | 77.8 |

32K prompt 对照：离线 32K-max 引擎约 **4,128 tok/s**，线上 1M-max 服务稳定约
**1,300 tok/s**（冷/热/第三次都约 25s；JIT 只在首个形状）。

结论：`max_model_len=1M` 让 QSA 在短/中上下文走慢路径，256K 约 2.1×、32K 约
3.2× 的 prefill 损失。JIT 只影响首次形状；稳态差异是 max-len 的 kernel 路径。
详见 [results/2026-12-06-qwen4-w8a8-optimization.md](../results/2026-12-06-qwen4-w8a8-optimization.md)。

## 配置优化轮（2026-12-06）

| 改动 | prefill | decode | 备注 |
|---|---:|---:|---|
| MI210 MoE 配置（MI325 `E=256,N=512`） | 2,632 | 79.8（64 token） | 启动不再提示 default |
| `--max-num-batched-tokens 32768` | 2,957 | 79.0（64 token） | KV 1,046,543 → 705,147 |
| fp8 KV + chunk 32768 + 1M | 1,032 | 76.4 | KV 1,581,088；容量档，prefill 慢 2.9× |

fp8 KV 在 gfx90a 无 FP8 ALU，长 prefill 是软件模拟；只作为容量档。
AMD MI350 的 -1~10% 是 gfx950 原生 FP8，不能外推。

## 短上下文

8K 上下文的 64 token 请求在 1.6 s 内完成，端到端约 40 tok/s。这个数字包含 prefill 和首个 decode 的调度开销，不是纯 decode 吞吐。

`--enforce-eager` 下同一模型约 8.6 tok/s；cudagraph 把 decode 拉到约 40–80 tok/s 区间。cudagraph 的启动代价是 torch.compile + capture，约 5–7 分钟。

## 显存和 KV

启动日志：

```text
Model loading took 36.41 GiB memory
GPU KV cache size: 1,046,543 tokens
Maximum concurrency for 262,144 tokens per request: 3.99x
```

| 项 | 值 |
|---|---:|
| GPU 权重 | 约 36.4GiB |
| KV 池 | 21.4GiB |
| 峰值激活 | 约 1.2GiB |
| CUDA graph | 约 0.2GiB |
| HBM 合计 | 约 59GiB / 64GiB |
| host PLE | 20.5GB pinned |

1M 窗口需要约 4 倍 KV。0.92 利用率下是 1,046,543 token，比 1,048,576 少 2,033 个；
把 `--gpu-memory-utilization` 提到 0.95 后，1M 档实测 KV **1,138,573 tokens**
（1.09×），完整 1M 容量可用。但 1M max-len 会拖慢 256K prefill（2,542 → 1,218），
原因见上面的 max_model_len 一节。完整 1M 请求的 prefill/decode 还没有验收，见
[roadmap.md](roadmap.md)。

## 与其他路径的对比

| 路径 | 上下文 | prefill | decode | 条件 |
|---|---:|---:|---:|---|
| vLLM W8A8（本仓库） | 256K | 2,393 / 2,542 | 73.8 / 83.5 | MI210，200W，单流，16 token 输出，256K-max |
| vLLM W8A8（本仓库，1M 档） | 256K | 1,218 | 77.8 | MI210，200W，单流，16 token 输出，`max-model-len 1048576` |
| llama.cpp Q6 + MTP | 256K | 841 | 39.6 | CT210 VF，160W，不同二进制 |
| llama.cpp Q6 + MTP | 128K | 1,025 | 42.1 | CT210 VF，160W |
| llama.cpp Q6（无 MTP） | 1M | 1,505 | 21.7 | CT210 VF，160W，text-only |
| llama.cpp Q6 + MTP | 9K | 3,008 | 90.7 | CT210 VF，250W |
| vLLM W8A8（Qwen3.8-27B） | 4K | — | 22–28 | MI210，200W，不同模型 |

这些数字的条件不同，不能直接说某条路径在所有场景都更快。能确认的是：

- 在 256K 长上下文，vLLM W8A8 的 prefill 和 decode 都高于 llama.cpp Q6 在同一硬件代际上的记录；
- 在 9K 短上下文，llama.cpp Q6 + MTP 的 decode 更高；
- 1M 只有 llama.cpp 的无 MTP 记录，vLLM 还没有验收。

完整的 llama.cpp 数据来自旧环境和不同的电源设置，仅作参考。Qwen3.8-27B 是 dense/GDN hybrid，不是 Qwen4 MoE，不能外推。

## 复现命令

```bash
~/vllm033/bin/python scripts/bench_openai_longctx.py \
  --base-url http://127.0.0.1:8000 \
  --model Qwen4-35B-A3B \
  --tokenizer "$HOME/qwen4-w8a8-exp" \
  --prompt-tokens 260000 \
  --max-tokens 16 \
  --nonce "$(date +%s)"
```

脚本输出 JSON，包含 `prompt_tokens`、`ttft_s`、`prefill_tok_s`、`decode_tok_s`。本页结果里的 `decode_tok_s` 按 `completion_tokens / (total_s - ttft_s)` 计算；脚本同时打印 `decode_after_first_tok_s`，按 `(completion_tokens - 1) / (total_s - ttft_s)` 计算。两个口径都只覆盖 16 个输出 token。同一 prompt 再跑一次会命中前缀缓存，TTFT 会降到 1 秒以内；要测真实 prefill，必须换 nonce。

## 测量边界

- decode 只统计 16 个输出 token，样本短，不能当作稳定吞吐。
- 单请求，`--max-num-seqs 1`；多并发未测。
- 功耗墙 200W，但没有逐次记录功耗和温度。
- Triton JIT 会让首次请求变慢；热请求才是稳定值。
- 256K 的 prompt 是重复文本，不是自然文档；真实文档的 token 分布和 attention 行为可能不同。
- 前缀缓存开启，重复请求的 TTFT 不代表 prefill 能力。

下一步的测量计划见 [roadmap.md](roadmap.md)。
