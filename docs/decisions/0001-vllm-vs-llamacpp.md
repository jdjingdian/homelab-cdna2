# 0001：主路径选 vLLM 还是 llama.cpp

- 状态：accepted
- 日期：2026-12-06

## 背景

目标是单张 MI210（64GB HBM）运行 Qwen4-35B-A3B，期望 256K 到 1M 上下文，同时保留可用的短上下文体验。MI210 是 CDNA2，有 int8 MFMA，没有 FP8 MFMA；Qwen4 有 20B n-gram embedding（PLE）需要放在 host。

## 选项

1. **llama.cpp + Q6 GGUF + MTP**：已在此前的 CT210/VF 环境验证，支持 1M，短上下文 decode 高；长上下文的 prefill 和 decode 较低。
2. **vLLM 0.33 + W8A8 experts + FP8 PLE host**：长上下文的 prefill/decode 更高；需要适配 vLLM 0.33 的 Qwen4Exp registry、config 改名、tokenizer 和 ROCm 库；MTP/DFlash 支持不完整。
3. **SGLang**：上游 main 没有 Qwen4；RadixArk 的 Qwen4 分支是另一套运行时，未采用。

## 实测对比

| 路径 | 上下文 | prefill | decode | 条件 |
|---|---:|---:|---:|---|
| vLLM W8A8 | 256K | 2,393 / 2,542 | 73.8 / 83.5 | MI210，200W，单流，16 token |
| llama.cpp Q6 + MTP | 256K | 841 | 39.6 | CT210 VF，160W，不同二进制 |
| llama.cpp Q6 + MTP | 128K | 1,025 | 42.1 | CT210 VF，160W |
| llama.cpp Q6（无 MTP） | 1M | 1,505 | 21.7 | CT210 VF，160W |
| llama.cpp Q6 + MTP | 9K | 3,008 | 90.7 | CT210 VF，250W |

条件不同，不能直接说某条路径在所有场景都更快。能确认的是：256K 长上下文 vLLM 更好，9K 短上下文 llama.cpp 更好，1M 目前只有 llama.cpp 记录。

## 决定

- **vLLM 作为 256K 长上下文主路径**；
- **llama.cpp Q6 保留为回退**：短上下文高 decode、vLLM 1M 未验收、或 vLLM 运行时出现问题时使用；
- 1M 在 vLLM 上验收前，不宣称 vLLM 覆盖完整窗口。

## 后果

- 需要维护 vLLM 0.33 的 config 改名、tokenizer 补丁和 ROCm core libs shim；
- vLLM 的 cudagraph 启动 5–7 分钟，服务化要留足超时；
- MTP 是 vLLM 的下一个优化点；DFlash 暂不接入；
- llama.cpp 的 GGUF 和旧脚本继续保留，不删除。
