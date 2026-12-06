# 0004：运行时选 vLLM 0.33 ROCm 7.2 nightly

- 状态：accepted
- 日期：2026-12-06

## 背景

官方 Qwen4-35B-A3B-FP8 的架构是 `Qwen4MoeForConditionalGeneration`。vLLM 需要同时满足：Qwen4 模型实现、ROCm/gfx90a 可运行、能加载 compressed-tensors W8A8、有 PLE host offload。

## 选项和实测

| 候选 | 结果 |
|---|---|
| vLLM 0.34.0 / 0.35.0rc1 发布 wheel | registry 只有 `Qwen4Exp*`；transformers pin 没有 `qwen4_moe`；不能直接加载官方架构 |
| 官方 `vllm/vllm-openai-rocm:qwen4` 镜像 | 版本合适，但镜像里 5.47GB 的层从 Docker Hub、DaoCloud、1ms 镜像只有 0.4–0.6MB/s；未在可用时间内拉完 |
| vLLM 0.33 rocm72 nightly | 有完整的 `vllm/models/qwen4_exp/`（AMD 后端、PLE pinned-host、MTP、QSA）；ROCm 7.2 + 系统栈；官方架构需要 config 改名到 Qwen4Exp |
| vLLM main / nightly cp314 | 有 `Qwen4Moe` 映射，但需要 Python 3.14 和 transformers 5.26-dev；当前环境是 Python 3.12 |
| SGLang | 上游 main 没有 Qwen4；RadixArk 分支未采用 |

## 决定

采用 vLLM 0.33.0rc1.dev229+rocm72（提交 `3966924d5`），配合：

- 官方 FP8 checkpoint 的 config 改名到 Qwen4Exp 族；
- `tokenizer_config.json` 补 `vocab_file`；
- 从 davetha 容器复制 ROCm 10 core libs，补 `librocprofiler-sdk.so.1`；
- cudagraph + `--language-model-only`。

## 后果

- 模型代码落后于 main；Qwen4Moe 的官方路径、MTP/DFlash 的最新修复不在这个版本；
- 需要维护 config 改名和 ROCm core libs shim；升级到 main 或官方镜像后可以删除；
- 0.33 的 MTP 支持存在（`Qwen4ExpMTP`），DFlash2 缺 Qwen4 target taps；
- 这个运行时不是 AMD 官方验证组合，升级前要重跑 4K 和 256K smoke。
