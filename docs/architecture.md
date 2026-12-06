# 架构

## 硬件

参考环境是一台 Dell R7515 上的 KVM 虚拟机，MI210 通过 PCIe 直通进入 guest。

| 项 | 值 |
|---|---|
| GPU | AMD Instinct MI210，`gfx90a`（CDNA2），64GB HBM2e，PCIe Gen4 x16 |
| 功耗墙 | 200W（宿主或 GPU 固件设置） |
| 主机 | Ubuntu 24.04，kernel 6.8，24 vCPU，64GB RAM（约 62GB 可用） |
| 存储 | 模型放在 NFS；参考环境 NFS 读速约 800MB/s |

MI210 没有 FP8 MFMA，有 int8 MFMA。这个差异决定了量化路径的选择：FP8 权重在 gfx90a 上要转成 BF16 或走 Triton 的 FP8 dequant 路径，而 int8 权重可以走 int8 矩阵乘。

## 软件栈

| 层 | 版本 | 作用 |
|---|---|---|
| 系统 ROCm | 7.2.4 | `hipcc`、HIP runtime、rocBLAS/hipBLASLt |
| ROCm core libs | TheRock 10.0 的 `_rocm_sdk_core/lib` | 补 `librocprofiler-sdk.so.1`，见 [reproduce.md](reproduce.md) |
| Python | 3.12 | venv |
| vLLM | `0.33.0rc1.dev229+g3966924d5.rocm72` | 推理引擎，Qwen4 模型实现 |
| torch | `2.13.0+git733fca1` | vLLM 0.33 的 ROCm 7.2 依赖 |
| transformers | 5.20.2 | Qwen4Exp 配置和 tokenizer |
| compressed-tensors | 0.17.0 | W8A8 checkpoint 解析 |
| amd-aiter | 0.1.26 | 未启用；MoE 走 Triton |

## 模型结构

模型名里的 35B 指语言主干的总参数，A3B 指每个 token 的激活参数。完整 checkpoint 还包含约 20B 的 n-gram embedding 和约 2B 的 MTP。

Qwen4-35B-A3B 不是普通 35B 模型。它的参数分为三部分：

- 35B 语言主干，每个 token 激活约 3B；
- 约 20B 的 n-gram embedding（PLE），分布在 layer 2，表大小约 20.5GB（FP8）；
- 1 层 MTP（约 2B），用于投机解码。

语言主干 40 层，按 3:1 交替 Gated DeltaNet（线性注意力）和 Qwen Sparse Attention（QSA，full attention + indexer）。MoE 有 256 个 routed experts，每 token 激活 8 个，另有 1 个 shared expert。

PLE 表不参与每层计算，只在 layer 2 按 n-gram id 查表；官方设计把这张表放在 host 内存。vLLM 的 `EngramConfig(cpu_offload=True)` 负责 pinned-host 存储和 UVA lookup。

## 运行时路径

```text
prompt
  │
  ├─ tokenizer (Qwen4Tokenizer + tiktoken.model)
  │
  ├─ embedding + layer 0..39
  │     ├─ Gated DeltaNet  (Triton/FLA, 30 层)
  │     ├─ QSA + indexer   (Triton, 10 层)
  │     ├─ hyper-connection (BF16)
  │     ├─ MoE             (int8 experts, Triton fused_moe)
  │     └─ layer 2: PLE n-gram lookup → pinned host table
  │
  ├─ lm_head
  └─ decode/cudagraph
```

W8A8 只改 routed experts（含 MTP experts）。attention、GDN、PLE proj、hyper-connection、shared expert、router 保持官方 BF16。这样做的原因见 [ADR 0002](decisions/0002-w8a8-expert-quantization.md)。

## 显存和内存预算

参考配置：`--max-model-len 262144 --max-num-seqs 1 --gpu-memory-utilization 0.92`。

| 项 | 大小 | 说明 |
|---|---:|---|
| GPU 权重 | 约 36.4GiB | W8A8 experts + BF16 其余 + FP8 PLE 元数据 |
| KV 池 | 21.4GiB | 日志 `GPU KV cache size: 1,046,543 tokens` |
| 峰值激活 | 约 1.2GiB | vLLM 启动日志 |
| CUDA graph | 约 0.2GiB | 参考配置只 capture batch 1/2 |
| HBM 合计 | 约 59GiB / 64GiB | 余量约 5GiB |
| host PLE | 20.5GB pinned | 不计入 HBM |
| host RAM 其余 | 约 16GB | 进程、page cache、系统 |

1M 上下文需要约 4 倍的 KV。当前池在 0.92 利用率下比 1,048,576 少 2,033 个 token；把利用率提到约 0.95，或用 `--kv-cache-memory=27737933824`（25.83GiB），可以覆盖完整窗口。该配置尚未验收，见 [roadmap.md](roadmap.md)。

## 为什么是 vLLM 0.33 的 ROCm 7.2 nightly

| 候选 | 结果 |
|---|---|
| vLLM 0.34.0 / 0.35.0rc1 发布 wheel | registry 只有 `Qwen4Exp*`，没有 `Qwen4MoeForConditionalGeneration`；transformers pin 也不含 `qwen4_moe` |
| 官方 `vllm/vllm-openai-rocm:qwen4` 镜像 | vLLM/transformers 版本合适，但镜像里有一个 5.47GB 层；从 Docker Hub、DaoCloud、1ms 镜像实测只有 0.4–0.6MB/s，未能在合理时间内拉完 |
| vLLM 0.33 rocm72 nightly | 有完整的 Qwen4Exp 模型代码（AMD 后端、PLE pinned-host、MTP、QSA），用 ROCm 7.2 + 系统栈；官方 FP8 checkpoint 需要把 config 改名到 Qwen4Exp |
| SGLang | 上游 main 没有 Qwen4；RadixArk 的 Qwen4 分支是另一套栈，未采用 |

0.33 的 ROCm 7.2 wheel 在 MI210 上能完成整模型推理，代价是 Qwen4 的 MTP/DFlash 集成不如 main 完整。后续如需 main 的 Qwen4Moe 支持，可以在 0.33 上继续打补丁，或等官方镜像/大层下载问题解决。

## 关键配置

| 配置 | 值 | 原因 |
|---|---|---|
| config 架构 | `Qwen4ExpForConditionalGeneration` | 0.33 registry 的入口；模型实现与 Qwen4Moe 同一套 |
| tokenizer `vocab_file` | `tiktoken.model` | ModelScope 包的 `tokenizer_config.json` 缺这个键 |
| chat template | `tokenizer-compat/chat_template.jinja` | 参考 tokenizer 没有内嵌 Jinja 模板 |
| `--language-model-only` | 开 | 纯文本，跳过 vision encoder |
| `--max-num-seqs 1` | 256K 基线 | 限制 GDN/mamba state 和 KV 分配 |
| cudagraph | 开 | decode 从 8.6 提到约 40–80 tok/s |
