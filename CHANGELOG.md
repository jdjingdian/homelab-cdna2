# Changelog

## 0.1.0 — 2026-12-06

初始版本。

- 建立仓库结构：README、docs、configs、scripts、models/manifests、results。
- 记录 Qwen4-35B-A3B 在 MI210 上的 vLLM 0.33 ROCm 7.2 运行时、W8A8 experts 量化、FP8 PLE host offload。
- 加入 256K 单流基线：prefill 2,393/2,542 tok/s，decode 73.8/83.5 tok/s。
- 加入复现指南、故障排查、ADR 和 2026-12 推进记录。
- 已知未完成：完整 1M 请求、MTP、DFlash2、多并发、AITER dense int8。

## 0.2.0 — 2026-12-06

- 系统 ROCm 7.2.4 安装 `rocprofiler-sdk` / `rocprof-compute` / `hsa-amd-aqlprofile`；
  服务改用系统 libs，不再依赖 ROCm 10 core shim。
- 优化轮：MI210 MoE 配置（prefill +3.5%）、chunk 32768（+12.3%）、
  fp8 KV 容量档（KV 1.58M，但 prefill 1.03K）、1M profile（KV 1.14M）。
- 关键发现：`max_model_len=1M` 让 QSA 在 256K/32K 走慢路径
  （256K 2,542→1,218；32K 4.1K→1.3K）。
- 目标更新：单流、无 MTP 下 256K prefill ≥5,000 / decode ≥150 tok/s。
- 新增 `results/2026-12-06-qwen4-w8a8-optimization.md`。
