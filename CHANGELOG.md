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

## 0.3.0 — 2026-12-06

- **QSA indexer max_model_len 修复**：indexer 的 MQA 打分宽度从页表容量
  （≈ `max_model_len/4`）改为批次 `max_seq_len`。1M profile 下 256K prefill
  **1,218 → 3,733–3,776 tok/s**，32K **→ 4,545/5,837**，1M 全窗口 **1,734 tok/s**；
  KV 1,139,620。单 1M profile 取代双 profile。
- **MoE 8192 配置**：内置 MI210 JSON 只到 4096，8192 chunk 回退；新增
  `M64/N64/K128/G1` entry，MoE kernel −12.5%，端到端 +1.4–2.6%
  （32K 5,918–5,959，256K 3,786–3,832）。通过 `VLLM_TUNED_CONFIG_FOLDER` 生效。
- **dense int8 v1 负结果**：QSA qkv/o + GDN out_proj 量化后 prefill 不变、
  decode −12%（Triton int8 Linear 在 gfx90a 不比 BF16 Cijk 快）；已回退。
- **QSA tile-union 原型**：R=8/BN=16 把 sparse attention kernel 从 24.5ms
  降到 11.0ms（**2.24×**），R=4/BN=32 2.18×；正确性与 fp32 参考同级；
  计入 union 构建后净 1.8–1.9×，预期端到端 −10%。
- 新增脚本：`bench_moe_int8_sweep.py`、`bench_qsa_sparse_triton.py`、
  `bench_qsa_tile_union.py`、`quantize_qwen4_dense_w8a8.py`、
  `moe-tuned-E256-N512-MI210.json`。
- 新增结果：indexer 修复、prefill kernel 调优、dense int8 负结果、
  tile-union 原型。
