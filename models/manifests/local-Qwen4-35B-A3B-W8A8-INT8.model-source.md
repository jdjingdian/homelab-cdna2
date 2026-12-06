# local-Qwen4-35B-A3B-W8A8-INT8

官方 Qwen4-35B-A3B-FP8 的 W8A8 INT8 派生变体：仅 routed experts（含 MTP experts）
用 per-output-channel int8 权重 + 动态 per-token int8 激活；attention/GDN/PLE proj/
hyper-connection/shared expert/router 保持官方 BF16；PLE 表保持 FP8 并 pinned-host。

| 项 | 值 |
|---|---|
| 模型库路径 | `/mnt/qnap/llm-models/Qwen4-35B-A3B/local-Qwen4-35B-A3B-W8A8-INT8` |
| 来源 | 本地生成，来自 `Qwen-Qwen4-35B-A3B-FP8`（ModelScope） |
| 生成工具 | `ai-infra/llm/model-library/scripts/convert_qwen4_fp8_to_w8a8.py` |
| 量化 | compressed-tensors `int-quantized`，权重 channel/int8 对称，激活 token/dynamic/int8 |
| PLE | 保持 FP8（`ngram_embedding.shard_*.weight` + 全局 `weight_scale`）；`text_config.ple_embedding_dtype=float8_e4m3fn` |
| 文件 | 56 个 payload，33 个 safetensors 分片，共 60,321,652,401 B（约 56.18 GiB） |
| 校验 | `SHA256SUMS` 本地生成；`conversion-report.json` 记录每个 shard 的转换数量 |
| License | apache-2.0 |

## 边界

- 仅 experts 量化，和官方 FP8 的量化范围一致；官方 FP8 的 `modules_to_not_convert` 保留全部 attention/GDN/PLE proj/hyper-connection/shared expert/router 为 BF16。
- 目标运行时应为支持 `Qwen4MoeForConditionalGeneration` 且支持 compressed-tensors W8A8 的 vLLM（main/qwen4 镜像）。
- 数值：单 expert 权重相对误差约 1.1%（FP8 dequant → int8 per-channel），需在全模型上做 4K 抽样对比。

