# 结果

命名：`YYYY-MM-DD-<模型>-<场景>.md` 和同名 `.json`。

每份结果至少包含：

- GPU、主机、运行时版本；
- 模型变体；
- 服务参数；
- 输入/输出 token 数、并发；
- TTFT、prefill、decode、HBM（如记录）、功耗墙/实测（如记录）；
- 是否命中前缀缓存、是否有 Triton JIT；
- 复现命令。

现有结果：

| 文件 | 内容 |
|---|---|
| [2026-12-06-qwen4-w8a8-256k.md](2026-12-06-qwen4-w8a8-256k.md) | Qwen4 W8A8，256K，单流冷/热/前缀缓存 |
| [2026-12-06-qwen4-w8a8-256k.json](2026-12-06-qwen4-w8a8-256k.json) | 同一组数据的机器可读版本 |
| [2026-12-06-qwen4-w8a8-optimization.md](2026-12-06-qwen4-w8a8-optimization.md) | 优化轮：max_model_len、chunk、MoE 配置、fp8 KV |
| [2026-12-06-qwen4-qsa-indexer-fix.md](2026-12-06-qwen4-qsa-indexer-fix.md) | QSA indexer max_model_len 修复：256K 1.2K→3.75K |
| [2026-12-06-qwen4-prefill-kernel-tuning.md](2026-12-06-qwen4-prefill-kernel-tuning.md) | prefill kernel 调优：MoE 8192 配置，32K 5.84K→5.96K |
| [2026-12-06-qwen4-dense-int8-negative.md](2026-12-06-qwen4-dense-int8-negative.md) | dense int8 v1 负结果：prefill 不变，decode -12% |
| [2026-12-06-qwen4-qsa-tile-union-prototype.md](2026-12-06-qwen4-qsa-tile-union-prototype.md) | QSA tile-union 原型：kernel 2.2×，预期整体 -10% |
