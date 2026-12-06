# 模型

模型权重不放在仓库里。仓库记录变体、来源、转换方法和校验值；权重放在你自己的模型库或 NFS。

模型名里的 35B 指语言主干的总参数，A3B 指每个 token 的激活参数；完整 checkpoint 还包含约 20B 的 PLE 和约 2B 的 MTP。

## 变体

| 变体 | 格式 | 角色 | 大小 | 说明 |
|---|---|---|---:|---|
| `Qwen-Qwen4-35B-A3B-FP8` | safetensors + fp8 | 主权重（上游） | 56.04GiB | 官方 FP8 checkpoint |
| `local-Qwen4-35B-A3B-W8A8-INT8` | safetensors + compressed-tensors int8 | 主权重（本地生成） | 约 56.2GiB | 只量化 routed experts；PLE 保持 FP8 |
| `unsloth-Qwen4-35B-A3B-UD-Q6_K_XL-gguf` | GGUF | 回退 | 54.0GiB | llama.cpp，含 MTP/mmproj |
| `Rogerus-Qwen3.8-27B-SmoothQuant-W8A8` | safetensors + compressed-tensors int8 | 旧生产 / 回滚 | 约 29GiB | davetha vLLM 0.28 的 Qwen3.8-27B |

Qwen4 GGUF 的 Q6/Q8/Q4 都在模型库里留档；本仓库的 vLLM 主路径只用 FP8 和 W8A8 两个变体。

## 官方 FP8

来源：ModelScope `Qwen/Qwen4-35B-A3B-FP8`，Apache-2.0。

- 架构：`Qwen4MoeForConditionalGeneration`
- 量化：`quant_method=fp8`，`weight_block_size=[128,128]`，dynamic activation
- 文件：33 个 safetensors、config、tokenizer、`tiktoken.model`、`tokenizer-compat/`
- 总量：56.04GiB
- 量化范围：只有 routed experts（以及 MTP experts）是 FP8。`modules_to_not_convert` 保留了 lm_head、embed_tokens、前两层的 attention/MLP/PLE proj、hyper-connection、shared expert、router 等 BF16
- PLE：`ngram_embedding.shard_0..127.weight` 为 FP8，配一个全局 `weight_scale`

参考 manifest：[`models/manifests/Qwen-Qwen4-35B-A3B-FP8.manifest.toml`](../models/manifests/Qwen-Qwen4-35B-A3B-FP8.manifest.toml)。

## W8A8 INT8

转换脚本：[`scripts/convert_qwen4_fp8_to_w8a8.py`](../scripts/convert_qwen4_fp8_to_w8a8.py)。

转换步骤：

1. 逐 shard 读取 FP8 `weight` 和 128×128 的 `weight_scale_inv`；
2. 按块反量化到 BF16；
3. 按输出通道做 symmetric int8 量化，`scale = max|w| / 127`；
4. 写 `weight`（int8）和 `weight_scale`（float32，形状 `[out,1]`）；
5. 其余 tensor 原样复制，包括 FP8 PLE 和它的 `weight_scale`；
6. 新 `config.json` 使用 compressed-tensors `int-quantized`，`targets` 只匹配 `mlp.experts.*`，`ignore` 保持 attention/GDN/PLE/hyper-connection 等 BF16；
7. 在 `text_config` 写 `ple_embedding_dtype: float8_e4m3fn`，让 vLLM 在全局 compressed-tensors 配置下仍选择 FP8 PLE。

量化范围与官方 FP8 一致：只有 experts。这样做的原因是 gfx90a 有 int8 MFMA、没有 FP8 MFMA；MoE 是每 token 的主要权重流量，int8 能让 Triton fused MoE 走 int8 路径。单个 expert 的相对误差约 1.1%。本次只做了单 expert 误差和 4K 输出连贯性检查；系统质量评测（例如 GSM8K 子集、固定 prompt 的 FP8/W8A8 输出对比）还没有做，列入 [roadmap.md](roadmap.md)。

参考 manifest：[`models/manifests/local-Qwen4-35B-A3B-W8A8-INT8.manifest.toml`](../models/manifests/local-Qwen4-35B-A3B-W8A8-INT8.manifest.toml)。manifest 的 `note` 描述的是模型产物本身；本仓库的 vLLM 0.33 运行通过 overlay 把 config 改到 Qwen4Exp 族，见 [reproduce.md](reproduce.md)。

## 模型库约定

参考环境的模型库使用 `<模型>/<发布者>-<变体>[-<格式>]/` 的一目录一产物布局。每个变体目录有：

- `manifest.toml`：来源、revision、文件大小和 SHA256、量化信息、许可证；
- `model-source.md`：人可读的来源说明；
- 权重、config、tokenizer；
- 可选 sidecar（MTP、mmproj），按变体各自复制，不共享。

本仓库的 `models/manifests/` 保存两个主变体的参考 manifest 和来源说明。manifest 里的路径是参考环境的模型库路径，复现时按自己的目录改。

## 下载和校验

```bash
export MODEL_ROOT=/path/to/models
modelscope download \
  --model Qwen/Qwen4-35B-A3B-FP8 \
  --local_dir "$MODEL_ROOT/Qwen4-35B-A3B/Qwen-Qwen4-35B-A3B-FP8"
```

校验：

- 文件数 55（33 个 safetensors + 22 个 config/tokenizer/文档）；
- 总大小 60,201,790,796 字节；
- 逐文件 SHA256 与 manifest 一致。

W8A8 产物没有上游 SHA；以 manifest 里的逐文件 SHA 和 `conversion-report.json` 为准。需要本地校验值时，在产物目录生成 `SHA256SUMS`：

```bash
cd /path/to/local-Qwen4-35B-A3B-W8A8-INT8
find . -maxdepth 2 -type f ! -name SHA256SUMS -print0 \
  | sort -z | xargs -0 sha256sum > SHA256SUMS
```

## Tokenizer 注意点

官方 ModelScope 包的 `tokenizer_config.json` 没有 `vocab_file` 键，但根目录有 `tiktoken.model`。直接 `AutoTokenizer.from_pretrained(..., trust_remote_code=True)` 会因为 `vocab_file=None` 报错。参考环境在 overlay 里补：

```json
"vocab_file": "tiktoken.model"
```

`tokenizer-compat/` 是给 Jinja 模板用的兼容目录；vLLM 的 chat 端点用 `tokenizer-compat/chat_template.jinja`。模型卡提示兼容模板的控制 token ID 可能与参考编码器不同，正常对话已跑通，长对话和工具调用还需要验证。

## 许可证

- Qwen4-35B-A3B / FP8：Apache-2.0；
- W8A8 派生权重：继承上游 Apache-2.0；
- GGUF 量化：遵循 unsloth 或对应发布者的许可证。
