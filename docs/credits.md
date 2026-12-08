# 参考项目和具体使用点

本项目的运行时、量化、回退路径和测量方法都来自公开工作。下面记录用了什么，方便追溯。

## davetha/mi210-llm-stack

仓库：<https://github.com/davetha/mi210-llm-stack>

使用到的部分：

- MI210（`gfx90a`）上的 vLLM 补丁和 AITER/CK int8 路径；
- `docs/43` 的 CK int8 GEMM、`docs/45` 的 AITER fast-path 调查、`docs/49`/`50` 的 fused MoE 结论；
- `docs/59` 的 MTP、`docs/60` 的 Qwen3.8 serving、`docs/61` 的 DFlash2、`docs/62` 的 attention partitioning；
- 功耗墙、风扇和测量方法；
- 参考环境的 `local/vllm-mi210:mi210-aiter-warm` 容器由这套栈构建。它同时用作 Qwen3.8-27B 回退，以及本次 `librocprofiler-sdk.so.1` 的 ROCm 10 core libs 来源。

没有直接搬 davetha 的 Qwen4 代码；Qwen4 的模型实现来自 vLLM。

## hyl64/mi210-qwen3.8-inference

仓库：<https://github.com/hyl64/mi210-qwen3.8-inference>

使用到的部分：

- `gfx90a` 的 W4A16 int8 marlin 和量化 kernel 经验；
- DFlash2 草稿、SGLang/vLLM 集成和 accept 归一化方法；
- `WORK_SUMMARY.md` 里关于 MI210 带宽、MFMA、GDN 和 262K 上下文的问题记录；
- `integration/vllm/` 的 DFlash delta 结构，作为后续评估 DFlash 的参考。

本项目的 W8A8 是 experts-only int8，不是 hyl64 的 W4A16 marlin；两者的 kernel 不通用。

## vLLM

仓库：<https://github.com/vllm-project/vllm>

使用到的部分：

- `vllm/models/qwen4_exp/` 的 Qwen4 模型实现；
- AMD 后端的 QSA、PLE、hyper-connection、MTP；
- 0.33.0rc1.dev229+rocm72 的 ROCm 7.2 wheel；
- 0.34/0.35 的 registry 和 requirements 作为版本判断依据。

## Qwen

- 模型：<https://modelscope.cn/models/Qwen/Qwen4-35B-A3B-FP8>
- 组织：<https://github.com/QwenLM>

使用到的部分：Qwen4-35B-A3B 权重、官方 FP8 checkpoint、`tiktoken.model`、`tokenization_qwen4.py`、`encoding_qwen4.py`、`tokenizer-compat/`。

## llama.cpp

仓库：<https://github.com/ggml-org/llama.cpp>

使用到的部分：`qwen4exp` 架构支持、GGUF 推理、MTP sidecar。参考环境的 Q6 回退还用了 `b12969` 及后续的 sdecwide 补丁；这些补丁不随本仓库分发。

## unsloth

仓库：<https://github.com/unslothai/unsloth>

使用到的部分：Qwen4-35B-A3B 的 UD-Q4/Q6/Q8 GGUF 量化。GGUF 的许可证遵循 unsloth 的发布说明。

## AMD ROCm / TheRock

- ROCm：<https://rocm.docs.amd.com>
- TheRock：<https://github.com/ROCm/TheRock>

使用到的部分：系统 ROCm 7.2.4 的 HIP、hipBLASLt、编译器；TheRock ROCm 10 的 `_rocm_sdk_core/lib`，用于补 `librocprofiler-sdk.so.1`。

## ModelScope

站点：<https://modelscope.cn>

使用到的部分：Qwen4 FP8 权重托管和文件 API。

## RadixArk

模型：<https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2>（revision `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`）

使用到的部分：官方 Qwen4-35B-A3B DFlash2 草稿权重（`block_size=8`、target taps `[19,23,27,31,35]`），已于 2026-12-08 归档至模型库 `RadixArk-Qwen4-35B-A3B-DFlash2-draft`，并在 SGLang ROCm 10.2 `gfx90a` 上实现全量 Target/Draft CUDA Graph 推理与 1M 原生 BF16 KV 共存。

## SGLang

仓库：<https://github.com/sgl-project/sglang>

使用到的部分：
- Qwen4 Day-0 支持（[PR #55182](https://github.com/sgl-project/sglang/pull/55182)，内置 RadixArk DFlash2 target taps）；
- AMD ROCm 纯 Triton 算子参考与移植：[PR #55190](https://github.com/sgl-project/sglang/pull/55190)（QSA Split-K）、[PR #55191](https://github.com/sgl-project/sglang/pull/55191)（HC 融合）、[PR #55192](https://github.com/sgl-project/sglang/pull/55192)（1-D M-RoPE）、[PR #55858](https://github.com/sgl-project/sglang/pull/55858)（PLE gate）、[PR #55399](https://github.com/sgl-project/sglang/pull/55399)（DFlash2 `conv+RMSNorm` 融合）；
- QSA 量化 KV 边界参考：[PR #37798](https://github.com/sgl-project/sglang/pull/37798)。

## 其他

- Hugging Face transformers：Qwen4Exp 配置、tokenizer 基类。
- compressed-tensors：W8A8 checkpoint 格式。
- PyTorch / triton：ROCm 7.2 运行时。
- Linux、NFS、KVM：参考环境的基础设施。

## 许可证和分发

本仓库的代码是 Apache-2.0。模型权重、GGUF、补丁和第三方代码遵循各自的许可证。仓库不包含模型权重，也不重新分发 davetha/hyl64 的补丁代码；需要时请从上游获取。
