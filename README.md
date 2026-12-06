# homelab-cdna2

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![GPU](https://img.shields.io/badge/GPU-AMD%20Instinct%20MI210-red)](https://www.amd.com/en/products/accelerators/instinct/mi200/mi210.html)
[![ROCm](https://img.shields.io/badge/ROCm-7.2.4-ee0000)](https://rocm.docs.amd.com)
[![vLLM](https://img.shields.io/badge/vLLM-0.33.0rc1-4b8bbe)](https://github.com/vllm-project/vllm)
[![Python](https://img.shields.io/badge/Python-3.12-3776ab)](https://www.python.org)
[![Status](https://img.shields.io/badge/status-256K%20verified-brightgreen)](docs/performance.md)
[![Stars](https://img.shields.io/github/stars/jdjingdian/homelab-cdna2?style=social)](https://github.com/jdjingdian/homelab-cdna2/stargazers)

在单张 AMD Instinct MI210（CDNA2 / `gfx90a`，64GB HBM）上运行 Qwen4-35B-A3B 的可复现记录。主路径是 vLLM 0.33（ROCm 7.2.4）+ W8A8 int8 experts + FP8 PLE pinned-host；llama.cpp GGUF 作为回退。仓库包含环境安装、模型转换、启动配置、基准脚本和实测数据。

项目当前验证到 256K 单流推理。完整 1M 请求、MTP/DFlash 投机解码和多并发仍在推进，状态见 [docs/roadmap.md](docs/roadmap.md)。

## 当前状态

| 项目 | 状态 | 说明 |
|---|---|---|
| 256K prefill/decode（单流） | 已验证 | prefill 2,542 tok/s，decode 83.5 tok/s（热请求） |
| 1M KV 池容量 | 已测量 | `GPU KV cache size: 1,046,543 tokens` |
| 完整 1M 请求 | 未验收 | 需 `--max-model-len 1048576` 并提高显存利用率 |
| MTP 3 draft | 运行时支持，未启用 | vLLM 0.33 有 `Qwen4ExpMTP` |
| DFlash2 | 未接入 | vLLM 0.33 的 Qwen4 模型没有 target-tap 实现 |
| 多并发 256K | 未测 | 当前 KV 池支持 3.99× 256K |
| llama.cpp Q6 回退 | 已验证（旧环境） | 见 [ADR 0001](docs/decisions/0001-vllm-vs-llamacpp.md) |

## 256K 实测

单请求，`--max-num-seqs 1`，输入约 259K token，输出 16 token，功耗墙 200W。

| 场景 | TTFT | prefill | decode |
|---|---:|---:|---:|
| 冷启动（含 Triton JIT） | 108.3 s | 2,393 tok/s | 73.8 tok/s |
| 热请求（不同 prompt） | 101.9 s | 2,542 tok/s | 83.5 tok/s |
| 相同 prompt，前缀缓存命中 | 0.81 s | — | 87.7 tok/s |

decode 只统计 16 个输出 token，数字用于比较路径，不作为稳定吞吐承诺。完整方法、显存和注意事项见 [docs/performance.md](docs/performance.md)。

## 环境

| 项 | 值 |
|---|---|
| GPU | AMD Instinct MI210，`gfx90a`，64GB HBM2e，200W |
| 宿主 | Ubuntu 24.04，kernel 6.8，24 vCPU，64GB RAM，PCIe 直通 |
| ROCm | 系统 7.2.4；从参考容器补 ROCm 10 core libs 以提供 `librocprofiler-sdk.so.1` |
| vLLM | `0.33.0rc1.dev229+g3966924d5.rocm72` |
| torch | `2.13.0+git733fca1` |
| transformers | 5.20.2 |
| 模型 | Qwen4-35B-A3B，W8A8 int8 experts + FP8 PLE |
| 上下文 | 262,144 已验证；KV 池 1,046,543 tokens |

## 架构

```mermaid
flowchart TB
  subgraph VM["Ubuntu 24.04 · 24 vCPU · 62GB usable RAM"]
    subgraph VLLM["vLLM 0.33 · torch 2.13"]
      M["Qwen4-35B-A3B<br/>W8A8 int8 experts<br/>BF16 attention/GDN"]
      P["PLE / n-gram table<br/>20.5GB pinned host"]
      K["KV cache<br/>1,046,543 tokens"]
    end
    R["ROCm 7.2.4 userspace<br/>+ rocprofiler-sdk shim"]
  end
  GPU["MI210 · 64GB HBM · gfx90a · 200W"]
  VLLM --> R --> GPU
```

显存预算和 token 路径见 [docs/architecture.md](docs/architecture.md)。

## 仓库结构

```text
homelab-cdna2/
├── README.md
├── CHANGELOG.md
├── docs/
│   ├── architecture.md        # 硬件、软件、显存预算
│   ├── reproduce.md           # 从裸机/VM 到服务
│   ├── models.md              # FP8/W8A8、转换、manifest
│   ├── performance.md         # 256K 基线与测量方法
│   ├── operations.md          # 启停、健康检查、回滚
│   ├── troubleshooting.md     # 实际踩坑与修复
│   ├── roadmap.md             # 1M、MTP、DFlash、AITER
│   ├── credits.md             # 参考项目与具体使用点
│   ├── index.md               # 文档索引
│   ├── decisions/             # ADR
│   └── progress/              # 月度推进记录
├── configs/
│   ├── vllm-qwen4-256k.sh
│   ├── vllm-qwen4.env
│   └── systemd/
│       ├── README.md
│       ├── vllm-qwen4.env.example
│       └── vllm-qwen4.service
├── scripts/
│   ├── check-gpu.sh
│   ├── prepare-qwen4-overlay.sh
│   ├── run-vllm-qwen4.sh
│   ├── bench_openai_longctx.py
│   ├── convert_qwen4_fp8_to_w8a8.py
│   └── README.md
├── models/
│   ├── README.md
│   └── manifests/             # 模型来源、SHA、量化信息
└── results/
    ├── README.md
    ├── 2026-12-06-qwen4-w8a8-256k.md
    └── 2026-12-06-qwen4-w8a8-256k.json
```

## 快速开始

完整步骤见 [docs/reproduce.md](docs/reproduce.md)。最小流程如下，命令中的路径需替换为你自己的环境。

```bash
# 0. 检查 GPU 与 dmesg 健康
scripts/check-gpu.sh

# 1. 安装 vLLM 0.33 ROCm 7.2 运行时（wheelhouse 和依赖，见文档）
# 2. 准备模型 overlay：改写 config，补 tokenizer vocab_file
scripts/prepare-qwen4-overlay.sh <MODEL_SRC> <OVERLAY_DIR>

# 3. 启动 256K 服务
MODEL_DIR=<OVERLAY_DIR> configs/vllm-qwen4-256k.sh

# 4. 验证
curl -s http://127.0.0.1:8000/v1/models
```

## 文档

| 文档 | 内容 |
|---|---|
| [architecture](docs/architecture.md) | 硬件、软件栈、显存和 token 路径 |
| [reproduce](docs/reproduce.md) | 从系统依赖到服务启动 |
| [models](docs/models.md) | 官方 FP8、W8A8 转换、模型库 manifest |
| [performance](docs/performance.md) | 256K 基准、对比和测量边界 |
| [operations](docs/operations.md) | 服务启停、健康、回滚 |
| [troubleshooting](docs/troubleshooting.md) | tokenizer、架构映射、rocprofiler 等实际问题 |
| [roadmap](docs/roadmap.md) | 1M、MTP、DFlash、AITER、多并发 |
| [credits](docs/credits.md) | 参考项目和使用到的具体部分 |
| [decisions](docs/decisions/) | 运行时、量化、PLE offload 的 ADR |
| [progress](docs/progress/) | 按月记录推进过程 |

## 已知限制

- 256K 只测了单流；多并发需要调整 `--max-num-seqs` 并检查每个序列的 GDN/mamba state。
- 1M 的 KV 池当前比完整窗口少 2,033 个 token；需要 `--max-model-len 1048576` 和约 0.95 的显存利用率，或用 `--kv-cache-memory=27737933824`（25.83GiB）。
- cudagraph 启动需要约 5–7 分钟（torch.compile + capture）；`--enforce-eager` 启动更快，但 decode 会降到约 8.6 tok/s。
- chat 端点使用 `tokenizer-compat/chat_template.jinja`。输出正常，但模型卡提示兼容模板的控制 token ID 可能与参考编码器不同，长对话和工具调用还需验证。
- PLE 表 20.5GB 固定在 host RAM；62GB 内存的机器不能再放 BF16 PLE（41GB）。
- 参考环境用 davetha 容器的 ROCm 10 core libs 补齐 `librocprofiler-sdk.so.1`。这是绕过方案，干净做法是安装与 ROCm 7.2.4 匹配的 `rocprofiler-sdk`。
- `pip install` 会因 `torch-c-dlpack-ext`（tilelang 的依赖）缺少 cp312 wheel 失败；参考环境用 `--no-deps` 安装全部 wheel，vLLM 不经过 tilelang 路径。
- dmesg 里的 `amdgpu_amdkfd_restore_userptr_worker ... hogged CPU` 是 pinned-host PLE 和权重加载触发的 KFD worker 警告，不是 GPU 复位；要关注的是 `reset`、`AER`、`KIQ/HDP timeout`。

## 致谢

这个项目直接建立在以下开源工作之上。

- [davetha/mi210-llm-stack](https://github.com/davetha/mi210-llm-stack)：MI210 的 vLLM `gfx90a` 补丁、AITER/CK int8 路径、功耗与测量方法。本项目的参考容器 `local/vllm-mi210:mi210-aiter-warm` 由这套栈构建，同时用作 Qwen3.8-27B 回退和 ROCm 10 core libs 来源。
- [hyl64/mi210-qwen3.8-inference](https://github.com/hyl64/mi210-qwen3.8-inference)：`gfx90a` 的 W4A16 int8 marlin、DFlash2 草稿、SGLang/vLLM 集成经验。
- [vLLM](https://github.com/vllm-project/vllm)：Qwen4 模型实现、ROCm 后端和 PagedAttention。
- [Qwen](https://github.com/QwenLM)：Qwen4-35B-A3B 模型、官方 FP8 checkpoint 和 tokenizer 参考实现。
- [llama.cpp](https://github.com/ggml-org/llama.cpp)：`qwen4exp` 支持和 GGUF 回退路径。
- [unsloth](https://github.com/unslothai/unsloth)：Qwen4 GGUF 量化。
- [AMD ROCm / TheRock](https://github.com/ROCm/TheRock)：ROCm 7.2.4 / 10.0 用户态、编译器和运行时库。
- [ModelScope](https://modelscope.cn)：模型托管和文件 API。

具体使用了哪些版本、补丁和参数，见 [docs/credits.md](docs/credits.md)。

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=jdjingdian/homelab-cdna2&type=Date)](https://star-history.com/#jdjingdian/homelab-cdna2&Date)

## License

代码采用 [Apache-2.0](LICENSE)。模型权重不随仓库分发，使用前请阅读上游模型卡和许可证：Qwen4-35B-A3B 为 Apache-2.0；GGUF 量化版本遵循对应发布者的许可证。
