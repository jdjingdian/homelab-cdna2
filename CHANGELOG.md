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

## 0.4.0 — 2026-12-08

vLLM 0.33 调优收尾 + **SGLang ROCm 10.2（Phase 1 & Phase 2）**全栈突破：

- **vLLM 0.33 25 轮调优收尾（2026-12-07）**：indexer 分块 GEMM + Triton union build + TunableOp + MoE BM64/BN128 + `hc-fast/actquant` 打包达成 200W 32K `7,489` / 256K `7,015` prefill、84.0 decode；160W MTP N=1 达 `96.45 tok/s`（`+20.4%`，1M `util=0.985` 零 OOM）。
- **SGLang ROCm 10.2 Phase 1（6 轮算子优化，补丁 `0001`–`0008`）**：
  - 独立 venv（ROCm 10.2.0 / PyTorch 2.14.0 / Triton 3.9.0，禁用 AITER/FlyDSL），从 Gate 1 基线 `4,637 / 35.03 tok/s` 拉升至 **256K `6,911–7,026` prefill / `76.9–81.0` decode**、**32K `7,818 / 85.8`**；
  - 完整 **1M 原生 BF16 KV 验收**（`1,122,752` KV，`1,018,062` tok 双针 NIAH 全命中，Prefill `5,299.2` / Decode `70.02 tok/s`，Peak VRAM `62.76 GiB`）；
  - 完成 **160W / 200W / 250W / 300W 满扇全功耗散热留档**：300W 32K 达 `9,866` / 256K `8,770` 但 40s HBM 触 92°C 保护，确认 **200W 为最佳长期甜蜜点**。
- **SGLang ROCm 10.2 Phase 2（Mega MoE + 混合 INT4/INT8 + `gfx90a` DFlash2，补丁 `0009`–`0012`）**：
  - **轨道 A（无损 W8A8 + 单卡零排序 Mega MoE INT8）**：200W 非投机 Decode 推至 **4K `105.5` / 32K `104.5` / 256K `91.7–96.5 tok/s`**，4K `c=5` 达 **`238.3 tok/s`**（`153.5W`）；
  - **轨道 B（新变体 `local-Qwen4-35B-A3B-MoE4-Dense8`）**：Routed INT4-G128（无借位 SWAR `sdot4` Mega MoE + 片上 `uint4` INT4→INT8 拆包 Prefill 2.49×）+ Dense INT8 三段专属核（彻底逆转 vLLM `-12%` 负结论），GPU 权重降至 **`20.81 GiB`**（省 `15.73 GiB`，原生分配 **1.67M** BF16 KV），200W 非投机 Decode 达 **4K `119.6` / 32K `118.2` / 256K `103.9–106.6 tok/s`**（10/10 + 250K NIAH 全过）；
  - **轨道 C（解锁 `gfx90a` DFlash2 `block_size=8` 全量 CUDA Graph）**：接入 [`RadixArk-Qwen4-35B-A3B-DFlash2-draft`](models/manifests/RadixArk-Qwen4-35B-A3B-DFlash2-draft.model-source.md)，真实数学达 **`196–212 tok/s`**、代码 **`136.5 tok/s`**、英文散文 **`116.6–128.4 tok/s`**、结构化长文 **`250–318 tok/s`**；**历史性达成单卡 64 GiB 1M 原生 BF16 KV + DFlash2 零 OOM 共存**（`1,188,992` KV，`1,018,062` tok 双针 NIAH 全中，Decode **`94.8 tok/s`**，Peak VRAM **`60.44 GiB`**）；
  - **KV Cache 量化定量结案**：明确坚持原生 BF16 KV（FP8/INT8 均 NO-GO）。
- 新增补丁、配置、转换脚本与评测报告：`patches/sglang-rocm102/0001..0012`、`configs/sglang/`、`scripts/convert_qwen4_fp8_to_moe4_dense8.py`、`scripts/sglang/`、`models/manifests/`（2 个新变体）、`results/2026-12-08-*.md`。

## 0.5.0 — 2026-12-09

上游 SGLang `main` 分叉迁移 + KV 扩容 + 四支柱量化质量与吞吐 A/B 最终选型 + 文档全历程重构：

- **上游 `main` 追踪分支与新补丁（`0013`–`0014`）**：基于最新 `main`（`70a304dcfd`）建立 [`jdjingdian/sglang@mi210-gfx90a`](https://github.com/jdjingdian/sglang/tree/mi210-gfx90a)（`c79830bfaa`），补齐 QSA 多组 pending ring（`qsa_ring_size`）、Qwen4 `aux_hidden_states` 捕获、`quark` `use_aiter()` 保护与 `serving_chat.py` 的 `qwen4` `skip_special_tokens=False` 修复。
- **256K 生产档 KV 扩容 +62%**：`--mem-fraction-static 0.89 --max-running-requests 4 --cuda-graph-max-bs-decode 4` 省出 `2.40 GiB` SSM 中间缓冲，使 `W8A8 + DFlash2` 原生 BF16 KV 从 `463,168` 增至 **`751,616` tokens**（`MoE4 + DFlash2` 达 **`1,403,648` tokens**）。
- **964 题四支柱质量与吞吐 A/B 评测（`W8A8-INT8` vs `MoE4-Dense8`）**：
  - 标准单轮榜与 250K RULER 统计无显著差异（964 题 `91.39%` vs `90.56%`, `McNemar p=0.358`；HumanEval `96.34%` 精确打平；非截断 IFEval `79.66%` 与原版 FP8 `79.8%` 持平）；
  - 真实 OpenCode 8 仓库编码任务 **W8A8 `8/8 (100%, 708s @160W)` 完胜 MoE4 `6/8 (75%, 1,198s @200W)`**，外部双盲裁判（`deepseek/deepseek-v4-pro`）裁决 **W8A8 4 : MoE4 1 : TIE 3**；
  - 4,039 Batch 解码日志抓出 `MoE4-Dense8` 在 `bs=4` DFlash2 (`M=32>8`) 下跌落全 256 专家整层反量化，吞吐仅 `112.4 tok/s`（慢于 W8A8 160W 的 `295.6 tok/s` 达 `2.63×`）；
  - 正式锁定 **`W8A8-INT8 + DFlash2`** 为 256K / Agent / 并发 / HiCache 生产主力，**`MoE4-Dense8 + DFlash2`** 为单卡 1M 原生 BF16 KV 专职档。
- 全面更新 `README.md`、`docs/performance.md`、`docs/architecture.md`、`docs/roadmap.md`、`docs/progress/2026-12.md`，完整串联 2026-12-06 → 12-09 每一步优化的做法与收益；归档 `results/2026-12-09-qwen4-w8a8-vs-moe4-quality-ab.md` 与 `eval/qwen4-quant-ab-20261208/`。
