# 模型

模型权重不放在仓库里。仓库记录变体、来源、转换方法和校验值；权重放在你自己的模型库或 NFS。

模型名里的 35B 指语言主干的总参数，A3B 指每个 token 的激活参数；完整 checkpoint 还包含约 20B 的 PLE 和约 2B 的 MTP。

## 变体

| 变体 | 格式 | 角色 | 大小（磁盘 / GPU） | 说明 |
|---|---|---|---:|---|
| `Qwen-Qwen4-35B-A3B-FP8` | safetensors + fp8 | 主权重（上游） | 56.04 GiB / — | 官方 FP8 checkpoint |
| `local-Qwen4-35B-A3B-W8A8-INT8` | safetensors + compressed-tensors int8 | 主权重（本地生成） | 56.18 GiB / 36.54 GiB | 只量化 routed experts；PLE 保持 FP8 |
| **`local-Qwen4-35B-A3B-MoE4-Dense8`** | safetensors + compressed-tensors mixed | 主权重（本地生成） | 39.9 GiB / **20.81 GiB** | routed experts INT4-G128 + dense 投影 INT8-ch；省 15.73 GiB，支持 1M 原生 BF16 KV + DFlash2 共存 |
| **`RadixArk-Qwen4-35B-A3B-DFlash2-draft`** | safetensors + BF16 | 草稿（DFlash2） | 753.7 MiB / 1.25 GiB | 5 层因果 GQA + 2048 滑窗（`block_size=8`），共享目标 `embed_tokens`/`lm_head` |
| `unsloth-Qwen4-35B-A3B-UD-Q6_K_XL-gguf` | GGUF | 回退 | 54.0 GiB / — | llama.cpp，含 MTP/mmproj |
| `Rogerus-Qwen3.8-27B-SmoothQuant-W8A8` | safetensors + compressed-tensors int8 | 旧生产 / 回滚 | 约 29 GiB / — | davetha vLLM 0.28 的 Qwen3.8-27B |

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

量化范围与官方 FP8 一致：只有 experts。这样做的原因是 gfx90a 有 int8 MFMA、没有 FP8 MFMA；MoE 是每 token 的主要权重流量，int8 能让 Triton fused MoE 走 int8 路径。单个 expert 的相对误差约 1.1%。2026-12-09 已完成四支柱 964 题系统质量评测（见 [2026-12-09 A/B 报告](../results/2026-12-09-qwen4-w8a8-vs-moe4-quality-ab.md)），验证 W8A8 在 IFEval（非截断 79.7% vs 原版 FP8 79.8%）、MATH-500（97.9%）、HumanEval（96.3%）、C-Eval（91.0%）、250K RULER（100%）与 OpenCode（8/8 100%）上几乎无损。

参考 manifest：[`models/manifests/local-Qwen4-35B-A3B-W8A8-INT8.manifest.toml`](../models/manifests/local-Qwen4-35B-A3B-W8A8-INT8.manifest.toml)。manifest 的 `note` 描述的是模型产物本身；本仓库的 vLLM 0.33 运行通过 overlay 把 config 改到 Qwen4Exp 族，见 [reproduce.md](reproduce.md)。

## Mixed INT4/INT8（`local-Qwen4-35B-A3B-MoE4-Dense8`）

转换脚本：[`scripts/convert_qwen4_fp8_to_moe4_dense8.py`](../scripts/convert_qwen4_fp8_to_moe4_dense8.py)（MI210 GPU 流式转换，约 452s）。

- **Group 0 (`pack-quantized` INT4-G128)**：31,488 个路由专家矩阵（含 MTP experts），7 点 MSE 最优裁剪对称 INT4 + BF16 scale（`avg_cos = 0.993838`, `min_cos = 0.982433`）；
- **Group 1 (`int-quantized` INT8 逐通道)**：250 个稠密投影（30×3 GDN `in_proj_qkv/z/out_proj` + 10×4 QSA `q/k/v/o_proj` + 40×3 `shared_expert`），对称 INT8（`avg_cos = 0.999833`, `min_cos = 0.999370`）；
- **保留原精度**：`embed_tokens`、`lm_head`、`hyper_connection`、`mlp.gate`、`shared_expert_gate`、`in_proj_a/b`、`conv1d`、`indexer`、`norms`、`visual` 以及 `20.5 GiB` FP8 PLE 表；
- **收益**：GPU 权重从 `36.54 GiB` 降至 **`20.81 GiB`**（省 `15.73 GiB`），配合 `patches/sglang-rocm102/0011` 的无借位 SWAR `sdot4` Mega MoE + 三段式 Dense INT8 核与片上 INT4→INT8 拆包 Prefill，通过 10/10 正确性（含 250K NIAH）与 1M 双针 NIAH，并首次实现单卡 64 GiB **1M 原生 BF16 KV + DFlash2 零 OOM 共存**。

参考 manifest：[`models/manifests/local-Qwen4-35B-A3B-MoE4-Dense8.manifest.toml`](../models/manifests/local-Qwen4-35B-A3B-MoE4-Dense8.manifest.toml)。

## DFlash2 草稿模型（`RadixArk-Qwen4-35B-A3B-DFlash2-draft`）

来源：Hugging Face `RadixArk/Qwen4-35B-A3B-Dflash2`（revision `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`，Apache-2.0）。

- 架构：`DFlash2DraftModel`，5 层因果 GQA + `sliding_window=2048` + `conv_kernel_size=2` + `selector_rank=256/top_k=16`，395M BF16 参数（单文件 `753.7 MiB`），Target Taps `[19, 23, 27, 31, 35]`，验证块宽 `block_size=8`，共享目标 `embed_tokens`/`lm_head`；
- 适用目标变体：`Qwen-Qwen4-35B-A3B-FP8`、`local-Qwen4-35B-A3B-W8A8-INT8` 与 `local-Qwen4-35B-A3B-MoE4-Dense8`；
- 参考 manifest：[`models/manifests/RadixArk-Qwen4-35B-A3B-DFlash2-draft.manifest.toml`](../models/manifests/RadixArk-Qwen4-35B-A3B-DFlash2-draft.manifest.toml)。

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
