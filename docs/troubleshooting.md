# 故障排查

本文只列实际遇到并解决的问题。每条给出症状、原因和处理方法。

## tokenizer 报 `vocab_file=None`

症状：

```text
TypeError: stat: path should be string, bytes, os.PathLike or integer, not NoneType
```

或：

```text
ValueError: missing vocabulary file: None
```

原因：官方 ModelScope 包的 `tokenizer_config.json` 没有 `vocab_file` 键，而 `tokenization_qwen4.py` 的 `Qwen4Tokenizer.__init__` 要求这个参数。根目录有 `tiktoken.model`。

处理：在 overlay 的 `tokenizer_config.json` 加：

```json
"vocab_file": "tiktoken.model"
```

`scripts/prepare-qwen4-overlay.sh` 会自动补。

## 架构不支持 `Qwen4MoeForConditionalGeneration`

症状：vLLM 启动时报模型架构不在 registry，或 transformers 不认识 `qwen4_moe`。

原因：vLLM 0.33/0.34/0.35 的发布 wheel 只注册 `Qwen4Exp*`；官方 checkpoint 的架构是 `Qwen4MoeForConditionalGeneration`。vLLM main 才有 `Qwen4Moe → Qwen4Exp` 的映射，且需要 transformers 5.26-dev 的 `qwen4_moe` 配置。

处理：参考环境把 config 改到 Qwen4Exp 族：

- `architectures`: `Qwen4ExpForConditionalGeneration`
- `model_type`: `qwen4_exp`
- `text_config.model_type`: `qwen4_exp_text`
- `vision_config.model_type`: `qwen4_exp_vision`

`scripts/prepare-qwen4-overlay.sh` 完成这些改动。模型实现与 Qwen4Moe 是同一套；改名是为了让 0.33 的 registry 和 transformers 5.20 能找到入口。

## `librocprofiler-sdk.so.1` 缺失

症状：

```text
ImportError: librocprofiler-sdk.so.1: cannot open shared object file
```

或自己做了空 stub 后：

```text
undefined symbol: rocprofiler_start_context
F ... rocprofiler_set_api_table not found
```

原因：ROCm 7.2.4 的 torch wheel 依赖 ROCm 的 profiler SDK；参考环境的系统 ROCm 没有安装这个库。空 stub 只满足 SONAME，不满足符号。

处理：

- 干净做法：安装与 ROCm 7.2.4 匹配的 `rocprofiler-sdk`；
- 参考做法：从 davetha vLLM 容器复制 TheRock ROCm 10 的 `_rocm_sdk_core/lib`，把 `LD_LIBRARY_PATH` 前置。具体命令见 [reproduce.md](reproduce.md)。

这套组合不是 AMD 验证矩阵；如果目标机器能装系统包，不要复制跨版本库。

## `torch-c-dlpack-ext` 安装失败

症状：

```text
ERROR: Could not find a version that satisfies the requirement torch-c-dlpack-ext
```

原因：vLLM 依赖 `tilelang`，`tilelang` 在 Python < 3.14 下依赖 `torch-c-dlpack-ext`；这个包在 cp312 没有可用 wheel。vLLM 的 Qwen4 路径不经过 tilelang。

处理：用 `--no-deps` 安装完整 wheelhouse：

```bash
pip install --no-index --no-deps wheelhouse/*.whl
```

或安装 vLLM 时排除 `tilelang`。参考环境用前一种。

## chat 请求报没有 chat template

症状：

```text
As of transformers v4.44, default chat template is no longer allowed ...
```

原因：Qwen4 的参考 tokenizer 没有内嵌 Jinja chat template，模型卡提供的是 `tokenizer-compat/chat_template.jinja`。

处理：启动时加：

```bash
--chat-template "$MODEL_DIR/tokenizer-compat/chat_template.jinja"
```

`/v1/completions` 不受影响；`/v1/chat/completions` 需要这个模板。

## 启动很慢，卡在 encoder/vision

症状：服务卡在 `encoder_runner.py`，EngineCore CPU 很高，`:8000` 不响应。

原因：加载了 multimodal 的 vision encoder，并做 encoder cache profiling。Qwen4 的视觉路径在 gfx90a 上没有验证，文本服务不需要它。

处理：加 `--language-model-only`。日志应出现：

```text
All limits of multimodal modalities supported by the model are set to 0, running in text-only mode
```

## cudagraph 启动 5–7 分钟

症状：启动日志长时间停在 `Capturing CUDA graphs`。

原因：torch.compile + 51 个 piecewise capture + partial/full graph。首次启动最慢，之后复用 `~/.cache/vllm/torch_compile_cache/`。

处理：调试阶段可以加 `--enforce-eager` 快速启动，但 decode 会降到约 8.6 tok/s。正式服务保留 cudagraph，并把 `TimeoutStartSec` 设到 1800。

## 256K 请求被拒绝或 OOM

症状：`max_model_len` 超限，或 KV cache 分配失败。

检查：

```bash
grep -E 'GPU KV cache size|Available KV cache|max_model_len' <log>
rocm-smi --showmeminfo vram
```

处理：

- 确认 `--max-model-len` 不小于你的 prompt + 输出；
- 降低 `--max-num-seqs`，减少每个序列的 GDN/mamba state；
- 提高 `--gpu-memory-utilization`（0.92 → 0.95）或直接设 `--kv-cache-memory`；
- 1M 完整窗口需要约 0.95 利用率或 `--kv-cache-memory=27737933824`（25.83GiB），还没验收。

## host 内存不足

症状：启动或推理时 `MemAvailable` 很低，系统开始回收 page cache，甚至 OOM。

原因：PLE 表 20.5GB 固定在 host（pinned）。62GB 机器上再放 BF16 PLE（41GB）不可行。

处理：

- 保持 FP8 PLE，不要换 BF16 PLE；
- 不要同时启动两个 vLLM/Qwen4 进程（每个都会 pin 一份 PLE）；
- 用 `free -g` 和 `smem` 看 pinned 内存；
- 必要时减少 page cache 压力，或换更大内存的机器。

## dmesg 里的 KFD 警告

```text
workqueue: amdgpu_amdkfd_restore_userptr_worker [amdgpu] hogged CPU for >10000us
```

这是 worker 占用 CPU 超过 10ms 的调度警告，常见于 pinned host 内存和权重加载。它不是 GPU 复位。需要关注的是 `amdgpu ... reset`、`AER`、`failed to flush HDP via KIQ`、`timeout waiting for kiq fence`。

## GPU 挂死/reset

症状：服务进程 D 状态，`rocm-smi` 超时，dmesg 出现 `KIQ/HDP timeout` 或 `GPU reset`。

处理：

1. 停止所有 GPU 实验；
2. 保存 `dmesg`、`amd-smi`、`rocm-smi` 输出；
3. 按机器的复位流程冷启动（iDRAC、宿主 power cycle 等）；
4. 恢复后先做 `rocm-smi` 和 `torch` matmul 的最小检查，再起模型；
5. 不要反复重启服务或连续加载不同大模型；12-04 的旧环境在 1M 运行后紧接加载 Q4 时挂死过，属于同类风险。

## 前缀缓存让 TTFT 看起来只有 1 秒

症状：第二次发同样 prompt，TTFT 从 100 秒降到 0.8 秒。

原因：vLLM 的 prefix caching 复用了 KV。

处理：测 prefill 时换一个 nonce 或改 prompt 的开头；测缓存效果时保留相同 prompt。两种结果要分开报告。

## NFS 预取被跳过

```text
Network filesystem (NFS4) detected but checkpoint total size exceeds 90% of available RAM. Skipping auto-prefetch.
```

这是正常的保守行为。模型仍会正常加载，只是启动时间更长。不要把 56GiB 权重复制到小容量系统盘；用 NFS 或大容量数据盘。
