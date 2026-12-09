# Qwen4-35B-A3B 量化质量 A/B 评测套件（`W8A8-INT8` vs `MoE4-Dense8`）

本目录包含 2026-12-08 至 2026-12-09 在单卡 MI210 (`gfx90a`) 上对 `local-Qwen4-35B-A3B-W8A8-INT8` 与 `local-Qwen4-35B-A3B-MoE4-Dense8`（均开启 DFlash2 `block_size=8`）执行四支柱质量对照评测的全部脚本与结构化结果。

完整解读与选型结论见 [results/2026-12-09-qwen4-w8a8-vs-moe4-quality-ab.md](../../results/2026-12-09-qwen4-w8a8-vs-moe4-quality-ab.md)。

## 文件说明

| 文件 | 作用 |
|---|---|
| `launch-eval-ab.sh` | 同口径启动 SGLang（`w8a8` 或 `moe4`），参数 100% 一致（`ctx=262656, mem_frac=0.89, max_req=4, bs=4, DFlash2 block_size=8`） |
| `01_kl_ppl_probe.py` | Pillar 1：4 域 7 篇 4,543 tokens 原生 `/generate` logprob 采样与 KL / JSD / PPL / Top-1 一致率比对 |
| `02_run_evalscope.sh` | Pillar 2：隔离 `evalscope 1.15.1` 跑 HumanEval (164)、IFEval (200)、MATH-500 (433)、C-Eval (156) |
| `03_longctx_256k_bench.py` | Pillar 3：124K & 250K RULER 多针检索、数值聚合与跨全文变量追踪 |
| `04_opencode_agent_suite.py` | Pillar 4：调用本地 `opencode` 在 8 个临时 git 代码库执行真实多轮编辑、调试与隐藏单测验收（AST 防作弊校验） |
| `05_analyze_and_judge.py` | 精确双侧 McNemar 配对假设检验 + 随机匿名化外部 OpenCode 双盲代码评审 |
| `results/` | 结构化汇总 JSON（原始 GB 级逐题预测 JSONL 与 HTML 报告由 `.gitignore` 排除） |
