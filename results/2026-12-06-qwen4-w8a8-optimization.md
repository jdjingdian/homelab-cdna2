# 2026-12-06 Qwen4-35B-A3B W8A8 优化轮

## 环境

| 项 | 值 |
|---|---|
| GPU | AMD Instinct MI210，`gfx90a`，64GB HBM，200W |
| 主机 | Ubuntu 24.04，24 vCPU，62GB 可用 RAM |
| 运行时 | vLLM `0.33.0rc1.dev229+g3966924d5.rocm72`，torch `2.13.0+git733fca1` |
| ROCm | 系统 7.2.4；`rocprofiler-sdk` / `rocprof-compute` / `hsa-amd-aqlprofile` 已安装 |
| 模型 | `local-Qwen4-35B-A3B-W8A8-INT8` |
| 服务 | 单请求，`--max-num-seqs 1`，cudagraph，`--language-model-only`，无 MTP |
| 客户端 | 同机 HTTP，stream=true |

## max_model_len 的影响

同一 259K token prompt、16 输出 token：

| `--max-model-len` | `--max-num-batched-tokens` | `--gpu-memory-utilization` | KV 池 | TTFT | prefill | decode |
|---:|---:|---:|---:|---:|---:|---:|
| 262,144 | 8192 | 0.92 | 1,046,543 | 101.9s | **2,542** | 83.5 |
| 262,144 | 32768 | 0.92 | 705,147 | 87.6s | **2,957** | 79.0 |
| 1,048,576 | 8192 | 0.95 | 1,138,573 | 212.8s | **1,218** | 77.8 |

32K prompt（32,654 token）：

| 运行时 | prefill | 说明 |
|---|---:|---|
| 离线 32K-max 引擎 | **4,128** | vLLM 进度条统计 |
| 线上 1M-max 服务 | **~1,300** | 冷/热/第三次都约 25s；JIT 只在首个形状 |

**结论**：`max_model_len=1M` 让 QSA 在短/中上下文走慢路径，256K 约 2.1×、32K 约 3.2×
的 prefill 损失。JIT 只影响首次形状；稳态差异是 max-len 的 kernel 路径。

## chunk 与 MoE 配置

| 改动 | prefill | decode | 备注 |
|---|---:|---:|---|
| 默认 MoE 配置 | 2,542 | 83.5 | 启动日志提示缺少 `E=256,N=512,device_name=AMD_Instinct_MI210.json` |
| 复制 MI325 `E=256,N=512` 到 MI210 | **2,632** | 79.8（64 token） | 日志不再提示 default |
| `--max-num-batched-tokens 32768` | **2,957** | 79.0（64 token） | KV 池降到 705,147 |

## fp8 KV

`--kv-cache-dtype fp8` + chunk 32768 + 1M / 0.95：

| KV 池 | 256K prefill | 256K decode |
|---:|---:|---:|
| **1,581,088**（1M 1.51×） | **1,032** | 76.4 |

容量显著提升，但 gfx90a 无 FP8 ALU，长 prefill 的软件模拟代价约 2.9×；
**只作为容量档，不作为速度档**。AMD MI350 的 -1~10% 是 gfx950 原生 FP8，不能外推。

## 测量边界

- 单流、无 MTP；decode 只统计 16 或 64 个输出 token，不能作为稳定吞吐承诺。
- 256K prompt 是重复文本；真实文档的 token 分布可能不同。
- 冷/热差异来自 Triton JIT；1M 档的 1.3K/1.2K 是稳态。
- 功耗墙 200W；逐次功耗/温度未记录。
- KV 池大小与 `max_model_len`、chunk、`gpu-memory-utilization` 三者共同变化。

## 复现

```bash
export LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib64
~/vllm033/bin/python scripts/bench_openai_longctx.py \
  --base-url http://127.0.0.1:8000 \
  --model Qwen4-35B-A3B \
  --tokenizer "$HOME/qwen4-w8a8-exp" \
  --prompt-tokens 260000 --max-tokens 16 \
  --nonce "$(date +%s)"
```

32K 对照用 `--prompt-tokens 32768 --max-tokens 32`。
