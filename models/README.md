# 模型

本目录记录模型来源和校验信息，不存放权重。权重放在本地模型库或 NFS。

## 目录

```text
models/
└── manifests/
    ├── Qwen-Qwen4-35B-A3B-FP8.manifest.toml
    ├── Qwen-Qwen4-35B-A3B-FP8.model-source.md
    ├── local-Qwen4-35B-A3B-W8A8-INT8.manifest.toml
    ├── local-Qwen4-35B-A3B-W8A8-INT8.model-source.md
    ├── local-Qwen4-35B-A3B-MoE4-Dense8.manifest.toml
    ├── local-Qwen4-35B-A3B-MoE4-Dense8.model-source.md
    ├── RadixArk-Qwen4-35B-A3B-DFlash2-draft.manifest.toml
    └── RadixArk-Qwen4-35B-A3B-DFlash2-draft.model-source.md
```

manifest 里的路径是参考环境的模型库路径（`/mnt/qnap/llm-models/...`）。复现时按自己的目录调整；文件大小和 SHA256 可以直接用于校验。

## 变体一览

| 变体 | 角色 | 来源 | 磁盘 / GPU 显存 | 说明 |
|---|---|---|---:|---|
| `Qwen-Qwen4-35B-A3B-FP8` | primary | ModelScope `Qwen/Qwen4-35B-A3B-FP8` | `56.04 GiB` / — | 官方 FP8；33 个 shard；只量化 experts |
| `local-Qwen4-35B-A3B-W8A8-INT8` | primary | 由官方 FP8 本地转换 | `56.18 GiB` / `36.54 GiB` | routed experts INT8；PLE 保持 FP8；其余 BF16 |
| **`local-Qwen4-35B-A3B-MoE4-Dense8`** | primary | 由官方 FP8 本地转换 | `39.9 GiB` / **`20.81 GiB`** | routed experts INT4-G128 + dense INT8-ch；省 `15.73 GiB`，支持 1M BF16 KV + DFlash2 共存 |
| **`RadixArk-Qwen4-35B-A3B-DFlash2-draft`** | **draft** | HF `RadixArk/Qwen4-35B-A3B-Dflash2` (`162f0a55c9d0…`) | `753.7 MiB` / `1.25 GiB` | DFlash2 5 层 BF16 草稿（`block_size=8`），共享目标 `embed_tokens`/`lm_head` |

下载和转换步骤见 [../docs/models.md](../docs/models.md)。

## 校验

官方 FP8：

- 55 个文件；
- 60,201,790,796 字节；
- 每个文件的 SHA256 与 manifest 一致。

W8A8：

- 33 个 safetensors + config/tokenizer/报告；
- 本地 `SHA256SUMS`；
- `conversion-report.json` 记录每个 shard 转换的 expert 数量。

## 许可证

- Qwen4-35B-A3B 与官方 FP8：Apache-2.0；
- W8A8 派生权重：继承上游 Apache-2.0；
- GGUF：遵循对应发布者。

