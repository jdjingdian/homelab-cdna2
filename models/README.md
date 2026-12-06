# 模型

本目录记录模型来源和校验信息，不存放权重。权重放在本地模型库或 NFS。

## 目录

```text
models/
└── manifests/
    ├── Qwen-Qwen4-35B-A3B-FP8.manifest.toml
    ├── Qwen-Qwen4-35B-A3B-FP8.model-source.md
    ├── local-Qwen4-35B-A3B-W8A8-INT8.manifest.toml
    └── local-Qwen4-35B-A3B-W8A8-INT8.model-source.md
```

manifest 里的路径是参考环境的模型库路径（`/mnt/qnap/llm-models/...`）。复现时按自己的目录调整；文件大小和 SHA256 可以直接用于校验。

## 两个主变体

| 变体 | 来源 | 大小 | 说明 |
|---|---|---|---|
| `Qwen-Qwen4-35B-A3B-FP8` | ModelScope `Qwen/Qwen4-35B-A3B-FP8` | 56.04GiB | 官方 FP8；33 个 shard；只量化 experts |
| `local-Qwen4-35B-A3B-W8A8-INT8` | 由官方 FP8 本地转换 | 约 56.2GiB | experts int8；PLE 保持 FP8；其余 BF16 |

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

