# 0002：为什么只量化 experts，并且用 W8A8

- 状态：accepted
- 日期：2026-12-06

## 背景

官方 Qwen4-35B-A3B-FP8 只把 routed experts（含 MTP experts）量化为 FP8；attention、GDN、PLE proj、hyper-connection、shared expert、router 保持 BF16。MI210 有 int8 MFMA，没有 FP8 MFMA。W8A8 的目标是让 MoE 的权重流量走 int8，同时不改变其余模块的数值。

## 选项

1. **直接跑官方 FP8**：vLLM 0.33 可以加载，但 gfx90a 上 FP8 没有硬件加速，Triton 走 dequant 路径；eager 下实测约 8.6 tok/s。
2. **W8A8 只量化 experts**：与官方 FP8 的量化范围一致；int8 权重 + 动态 per-token int8 激活；MoE 走 Triton int8；其余 BF16。
3. **gpuworks W8A8（BF16 PLE）**：标准 compressed-tensors，但 PLE 是 BF16，host 需要约 38GB；62GB 内存的机器风险高。
4. **Quark 量化**：可以用 AMD Quark 重新量化，但需要完整的 BF16 模型或流式处理；本次直接用自写脚本做 FP8 block → int8。

## 决定

采用选项 2：

- 只量化 routed experts（含 MTP experts）；
- 权重 per-output-channel symmetric int8，激活动态 per-token int8；
- PLE 保持 FP8，pinned-host；
- attention/GDN/PLE proj/hyper-connection/shared expert/router 保持 BF16。

## 后果

- 单个 expert 的 FP8 dequant → int8 相对误差约 1.1%；全模型的输出质量需要抽样对比；
- MoE 走 Triton int8，不依赖 AITER 的 CK int8 MoE（gfx90a 没有有效的 CK 2-stage int8 MoE）；
- MTP experts 也是 int8，后续启用 MTP 时不需要再转权重；
- W8A8 产物的文件数与 FP8 相同，约 56.2GiB。
