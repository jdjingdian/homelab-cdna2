# Qwen-Qwen4-35B-A3B-FP8

官方 Qwen4-35B-A3B FP8 checkpoint（vLLM 原生 Qwen4 栈的主权重）。

| 项 | 值 |
|---|---|
| 模型库路径 | `/mnt/qnap/llm-models/Qwen4-35B-A3B/Qwen-Qwen4-35B-A3B-FP8`（SMB `/Volumes/artifacts/...`） |
| 来源 | ModelScope `Qwen/Qwen4-35B-A3B-FP8` |
| 权重 revision | `54a98b12d7a5dd39a08a18ef059aa1589dad445c` |
| config revision | `440cf841565a033435b07eed2257bcc0b3e3bc7b` |
| 格式 | transformers safetensors，FP8 block 128×128（`quant_method=fp8`） |
| 架构 | `Qwen4MoeForConditionalGeneration`，40 层，256 experts/8 active，MTP 1 层 |
| 文件 | 55 个 payload，33 个 safetensors 分片，共 60,201,790,796 B（约 56.07 GiB） |
| 下载 | 2026-12-06，`curl` 直连 ModelScope resolve URL，3 并发；日志 `.store/logs/qwen4-fp8-download-20261206.log` |
| 校验 | 55/55 文件大小与 ModelScope API 一致；本地 SHA256 与上游 55/55 一致，见 `SHA256SUMS` |
| License | apache-2.0 |

## 用途与边界

- vLLM 0.34/0.35 发布版只注册 `Qwen4Exp*`；官方 FP8 的 `Qwen4MoeForConditionalGeneration` 需要 vLLM main/nightly 或配置改名实验，见任务 `12-06-vm108-qwen4-vllm-w8a8-dflash`。
- 官方 recipe：GPU 权重约 39.7GB，N-gram/PLE 表约 20.5GB 默认 pinned-host。
- 仅 routed experts 为 FP8（含 MTP experts）；其余 attention/GDN/PLE proj/hyper-connection/shared expert/router 保持 BF16。
- PLE 表为 FP8（`ngram_embedding.shard_*.weight` + 全局 `weight_scale`）。

## 每文件 upstream revision

| 文件组 | revision |
|---|---|
| `safetensors (33)` | `54a98b12d7a5…` |
| `.gitattributes` | `54a98b12d7a5…` |
| `LICENSE` | `4b9b611fcf2d…` |
| `README-tokenizer.md` | `6546e5fbbc04…` |
| `README.md` | `c6531aefd414…` |
| `config.json` | `440cf841565a…` |
| `configuration.json` | `f44e3a280472…` |
| `encoding_qwen4.py` | `8e7401059cf9…` |
| `generation_config.json` | `54a98b12d7a5…` |
| `model.safetensors.index.json` | `54a98b12d7a5…` |
| `preprocessor_config.json` | `54a98b12d7a5…` |
| `processing_qwen4.py` | `54a98b12d7a5…` |
| `processor_config.json` | `54a98b12d7a5…` |
| `qwen4_detector.py` | `54a98b12d7a5…` |
| `tiktoken.model` | `54a98b12d7a5…` |
| `tokenization_qwen4.py` | `ca1bcb16881e…` |
| `tokenizer-compat/` | `54a98b12d7a5…`, `775e0ec81198…`, `d713b75dc45a…` |
| `tokenizer_config.json` | `54a98b12d7a5…` |
| `video_preprocessor_config.json` | `54a98b12d7a5…` |

