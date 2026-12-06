# Changelog

## 0.1.0 — 2026-12-06

初始版本。

- 建立仓库结构：README、docs、configs、scripts、models/manifests、results。
- 记录 Qwen4-35B-A3B 在 MI210 上的 vLLM 0.33 ROCm 7.2 运行时、W8A8 experts 量化、FP8 PLE host offload。
- 加入 256K 单流基线：prefill 2,393/2,542 tok/s，decode 73.8/83.5 tok/s。
- 加入复现指南、故障排查、ADR 和 2026-12 推进记录。
- 已知未完成：完整 1M 请求、MTP、DFlash2、多并发、AITER dense int8。
