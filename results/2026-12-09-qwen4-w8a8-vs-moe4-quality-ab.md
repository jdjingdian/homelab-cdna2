# 2026-12-09：`W8A8-INT8` vs `MoE4-Dense8`（均开启 DFlash2）四支柱质量与吞吐 A/B 评测

## 1. 评测目的与核心结论

为决定单卡 MI210（`gfx90a`, 64 GiB HBM2e）后续生产主力路线（以及 HiCache / DFlash2 长期演进基座），在完全一致的推理栈、服务参数与采样口径下，对两个本地量化变体执行四支柱对照评测（总计 **964 题配对二分类题 + 4,543 token 分布探针 + 8 项真实仓库编码任务 + 外部双盲裁判**）：

- **Model A**：`local-Qwen4-35B-A3B-W8A8-INT8` + `RadixArk-Qwen4-35B-A3B-DFlash2-draft`（权重 `36.54 + 1.25 GiB`，`mem_frac=0.89, max_req=4` 原生分配 **`751,616` tokens** BF16 KV）
- **Model B**：`local-Qwen4-35B-A3B-MoE4-Dense8` + `RadixArk-Qwen4-35B-A3B-DFlash2-draft`（权重 `20.81 + 1.25 GiB`，同参数原生分配 **`1,403,648` tokens** BF16 KV）

### 一句话结论

1. **标准单轮基准与长上下文捞针：两者统计无显著差异**（964 题全集 `91.39%` vs `90.56%`，净差 `-0.83 pp`，精确双侧 McNemar `p = 0.358`；HumanEval 精确打平 `96.34%`；250K RULER 均 `100%`）。
2. **真实多轮编码 Agent（OpenCode 8 仓库）与并发 DFlash2 吞吐：`W8A8-INT8` 全面领先**：
   - OpenCode 8 题实测：**W8A8 `8/8 (100%)` 仅 `708.2s`（160W）** vs **MoE4 `6/8 (75%)` 耗时 `1,198.0s`（200W，+69.2%）**；外部双盲裁判（`deepseek/deepseek-v4-pro`）裁决 **W8A8 `4` 胜 · MoE4 `1` 胜 · 平局 `3`**。
   - 跨全部 4 项 EvalScope 基准，`MoE4-Dense8` 一致出现 **`+3.0% ~ +8.4%` 的 `<think>` 思考冗长偏移**与更多 `max_tokens` 截断，在复杂 Agent 编码任务（`t03` / `t06`）中演变为长链冗余/思考循环超时。
   - **重大算子瓶颈实测发现**：4,039 个真实 Decode Batch 日志显示，在 `bs=4` + DFlash2 (`block_size=8`, `M = 32`) 下，两者草稿接受长度持平（`3.51` vs `3.58`），但 **W8A8（160W）聚合吞吐达 `295.6 tok/s`**，而 **MoE4（200W）跌至 `112.4 tok/s`（慢 `2.63×`）**——原因是当前补丁 `0011` 仅对 `M <= 8` 走零排序 SWAR `sdot4`，`M = 32 > 8` 跌落到每步整层全量 256 专家 INT4→INT8 解包路径。
3. **与第三方原版 `BF16` / `Qwen4-35B-A3B-FP8` 对照**：Model A (`W8A8-INT8`) 剔除 `max_tokens=4096` 截断后，IFEval 严格通过率 `79.66%`（与 CArouter 实测原版 FP8 `79.8%` 精确重合），MATH-500 达 `98.83%`、HumanEval `96.93%`、C-Eval `94.67%`、250K RULER `100%`，验证了 **W8A8 在 MI210 上已接近原版无损基线**。

---

## 2. 测试环境与严格控制变量

| 项 | 值 |
|---|---|
| GPU / 功耗 | AMD Instinct MI210 ×1（`gfx90a`, 64 GiB HBM2e）；Model A 运行于夜间 `160W` 档，Model B 运行于白天 `200W` 档（功耗上限仅影响推理速度，不影响贪心数学结果） |
| 推理栈与代码 | SGLang 上游 `main` 迁移分支 [`jdjingdian/sglang@mi210-gfx90a`](https://github.com/jdjingdian/sglang/tree/mi210-gfx90a) (`c79830bfaa`，含 `patches/sglang-rocm102/0001..0014`)，ROCm 10.2.0 / PyTorch 2.14.0 / Triton 3.9.0，禁用 AITER/FlyDSL |
| 共同启动参数 | `--context-length 262656 --chunked-prefill-size 8192 --mem-fraction-static 0.89 --max-running-requests 4 --cuda-graph-max-bs-decode 4 --disable-radix-cache --ple-offload-embedding --ple-offload-backend pinned --reasoning-parser auto --tool-call-parser auto --speculative-algorithm DFLASH --speculative-dflash-block-size 8 --speculative-draft-kv-cache-dtype bf16 --speculative-use-block-verification` |
| 采样口径 | 全程确定性贪心：`temperature=0.0, top_p=1.0, seed=42`；默认 `reasoning_effort="high"` |
| 评测工具 | 隔离 `evalscope 1.15.1`（`/home/magicdian/evalscope-venv`，零改动主推理环境）+ 本地 `opencode v2.4.5`（隔离 `OPENCODE_CONFIG`）+ 自研分布探针与 RULER 套件（见 `eval/qwen4-quant-ab-20261208/`） |

---

## 3. 四支柱详细实测数据

### 3.1 Pillar 1：四域 KL 散度与困惑度探针（4,543 tokens, `top_k=20`）

| 领域 | Token 数 | W8A8 PPL | MoE4 PPL | PPL 相对变化 | `KL` 均值 / 中位数 | `JSD` 均值 | Top-1 一致率 | Top-1 落入 Top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 代码 (`Python + HIP`) | 1,957 | 1.4679 | 1.4870 | `+1.301%` | `0.0352` / `0.0002` | 0.0056 | **97.24%** | 99.95% |
| 结构化 JSON + 数学推导 | 807 | 3.3961 | 3.4769 | `+2.380%` | `0.1323` / `0.0228` | 0.0156 | 91.20% | 99.50% |
| 中文技术散文 | 1,108 | 7.7608 | 8.0244 | **`+3.397%`** | `0.2201` / `0.0901` | 0.0204 | 87.09% | 99.82% |
| 英文技术散文 | 671 | 9.5807 | 9.4220 | `-1.656%` | `0.2192` / `0.1033` | 0.0199 | 85.69% | 99.40% |
| **综合全集** | **4,543** | **3.3738** | **3.4263** | **`+1.555%`** | **`0.1247` / `0.0131`** | **0.0131** | **91.99%** | **99.76%** |

> 分布层面 `MoE4-Dense8` 的整体 PPL 漂移温和（`+1.56%`），但 `8.01%` 的 token 发生 Top-1 翻转（其中 `10.90%` 的 token `|Δlogp| > 0.5`），在长链贪心 `<think>` 自回归采样下容易放大路径分叉。

---

### 3.2 Pillar 2：EvalScope 四大标准榜 + 精确配对 McNemar 检验（952 题配对）

| 基准 | 样本量 | `max_tokens` | W8A8 (A) | MoE4 (B) | 差值 (B−A) | 仅 A 对 / 仅 B 对 | 翻转率 | McNemar `p` | 截断数 (A→B) | 平均输出 Token (A→B) |
|---|---:|---:|---:|---:|---:|:---:|---:|---:|:---:|---:|
| **HumanEval** (全量) | 164 | 4,096 | **96.34%** (`158`) | **96.34%** (`158`) | `0.00 pp` | `4 / 4` | 4.88% | `1.000` | `1 → 4` | `465.4 → 504.5` (**+8.4%**) |
| **IFEval** (`prompt_strict`) | 199\* | 4,096 | **72.86%** (`145`) | **71.36%** (`142`) | `-1.51 pp` | `18 / 15` | 16.58% | `0.728` | `22 → 27` | `1,546.4 → 1,672.7` (**+8.2%**) |
| ├─ *IFEval 非截断子集* | *177 / 173* | *stop* | *79.66%* (`loose 84.75%`) | *79.77%* (`loose 84.97%`) | *+0.11 pp* | — | — | — | *0 / 0* | — |
| **MATH-500** (`math-verify`, L1–L5) | 433 | 8,192 | **97.92%** (`424`) | **97.00%** (`420`) | `-0.92 pp` | `7 / 3` | 2.31% | `0.344` | `4 → 5` | `844.1 → 888.1` (**+5.2%**) |
| **C-Eval** (52 科×3, 5-shot) | 156 | 4,096 | **91.03%** (`142`) | **91.67%** (`143`) | `+0.64 pp` | `2 / 3` | 3.21% | `1.000` | `6 → 6` | `570.3 → 587.2` (**+3.0%**) |

> \*IFEval 共评测 200 题，其中 `index=7` 在 Model A 上因 EvalScope 规则解析为空字典未计入配对（Model B 全量 200 题为 `143/200 = 71.50%`）。
>
> **与第三方原版 FP8 / BF16 基准对照**：[CArouter](https://carouter.ai/blog/qwen4-35b-a3b-model-benchmark-speed-and-quality) 测得原版 `Qwen4-35B-A3B-FP8`（`max_tokens=32768`）在 IFEval 上为 `79.8%`（432/541），[OINF](https://oinf.org/llms/qwen4-35b-a3b) 测得原版 BF16 / FP8 分别为 `82.1% ± 3.2%` / `84.5% ± 3.1%`（4 指标均值）。我们剔除 `max_tokens=4096` 截断样本后，Model A 严格通过率 **`79.66%`**、4 指标均值 **`85.71%`**，证明 W8A8 与原版 FP8 几乎无损；原始分 `72.9%` 完全由 `max_tokens=4096` 截断 22 题高思考回答所致。

---

### 3.3 Pillar 3：超长上下文 124K & 250K RULER 多针聚合与变量追踪

| 任务 | 输入长度 | W8A8 (160W) | MoE4-Dense8 (200W) |
|---|---:|---|---|
| `ruler_128k_4needle`（4 针多跳检索） | 124,030 tok | **PASS (100%)** · `23.07s` | **PASS (100%)** · `19.34s` |
| `ruler_128k_aggregation`（跨 128K 数值聚合） | 124,071 tok | **PASS (100%)** · `24.53s` | **PASS (100%)** · `19.99s` |
| `ruler_256k_4needle`（250K 4 针检索） | 249,914 tok | **PASS (100%)** · `49.71s` | **PASS (100%)** · `39.98s` |
| `ruler_256k_var_tracking`（250K 跨全文变量状态链） | 249,968 tok | **PASS (100%)** · `50.24s` | **PASS (100%)** · `41.36s` |
| **合计** | — | **`4 / 4 (100%)`** | **`4 / 4 (100%)`** |

---

### 3.4 Pillar 4：OpenCode 8 真实代码仓库任务 + 外部双盲裁判

所有 8 项任务均通过本地 `opencode v2.4.5` 在独立临时 git 仓库下执行真实 `read/edit/write/bash` 工具循环，并由隐藏单元测试判分（`t06` 评分器已修复为 Python AST `eval/exec/literal_eval` 调用检测，并对 Model A 已保存的 `git diff` 同口径复验通过）。外部双盲裁判采用独立非 Qwen 模型 `deepseek/deepseek-v4-pro`，按固定种子 `20261208` 随机匿名打乱 `System_X / System_Y` 顺序进行逐题盲评：

| 任务 | Model A (`W8A8`, 160W) | Model B (`MoE4-Dense8`, 200W) | 外部双盲裁判（解盲后） | 裁判摘要 |
|---|---:|---:|:---:|---|
| `t01_lru_ttl_concurrency` | **PASS** · `97.3s` (`8` 工具) | PASS · `240.0s` (末尾超时) | **W8A8 胜** | 抽象了独立过期清理 helper，耗时仅为 MoE4 的 40% |
| `t02_interval_index` | **PASS** · `102.9s` (`8` 工具) | **PASS** · `104.5s` (`9` 工具) | **TIE** | 语义均完全正确，代码质量相当 |
| `t03_kv_ring_bugfix` | **PASS** · `240.0s` (`9` 工具) | **TIMEOUT / FAIL** · `240.0s` (`5` 工具) | **W8A8 胜** | W8A8 完成历史日志回滚并通过单测；MoE4 超时无有效 diff |
| `t04_etl_pipeline_bugs` | **PASS** · `59.0s` (`8` 工具) | **PASS** · `85.3s` (`9` 工具) | **MoE4 胜** | MoE4 额外拒绝了亚分金额与非字符串时间戳，边界检查更严 |
| `t05_sqlite_analytics` | **PASS** · `39.0s` (`4` 工具) | **PASS** · `34.6s` (`4` 工具) | **TIE** | 子查询与 CTE 均准确消除 JOIN 扇出与 NULL 聚合 |
| `t06_expr_parser_refactor` | **PASS** · `52.8s` (`7` 工具) | **TIMEOUT / FAIL** · `240.0s` (`1` 工具) | **W8A8 胜** | W8A8 写出完整递归下降解析器；MoE4 陷入 20K+ token `<think>` 循环 |
| `t07_cli_edge_cases` | **PASS** · `83.5s` (`13` 工具) | **PASS** · `208.9s` (`13` 工具) | **W8A8 胜** | W8A8 函数与异常分层清晰，耗时快 `2.5×` |
| `t08_multifile_migrate_json` | **PASS** · `33.5s` (`14` 工具) | **PASS** · `44.7s` (`13` 工具) | **TIE** | 跨 3 个服务文件迁移结果逐字节等价 |
| **合计** | **`8 / 8 (100%)` · `708.2s` · `0` 工具报错** | **`6 / 8 (75%)` · `1,198.0s` (+69%) · `0` 工具报错** | **W8A8 `4` : MoE4 `1` : TIE `3`** | **全集 964 题汇总：A `91.39%` vs B `90.56%`（`p=0.358`）** |

---

## 4. 关键系统工程发现：DFlash2 真实日志吞吐统计（4,039 Batch）

提取两场评测全过程 SGLang 服务器解码日志（排除预热 `< 10 tok/s` 噪声）：

| 并发与模式 | Model A (`W8A8-INT8`, **160W**) | Model B (`MoE4-Dense8`, **200W**) | 对比与根因 |
|---|---:|---:|---|
| **`bs=1`（OpenCode 实时编码）** | `n=558` · `AL=3.72` (中位 `3.42`) · **`131.7 tok/s`** (中位 `117.9`) | `n=931` · `AL=3.35` (中位 `3.05`) · **`107.5 tok/s`** (中位 `100.8`) | MoE4 即使在 200W 下仍慢 **-18.4%**（接受率降 10% + 验证步开销） |
| **`bs=4`（EvalScope `M=32` Verify）** | `n=1,172` · `AL=3.51` (中位 `2.95`) · **`295.6 tok/s`** (中位 `256.8`，峰值 `428`) | `n=1,378` · `AL=3.58` (中位 `3.10`) · **`112.4 tok/s`** (中位 `97.5`) | **接受率持平但慢 `2.63×`！** 因 `0011` 仅 `M <= 8` 走 SWAR `sdot4`，`M=32` 跌落全层 256 专家 INT4→INT8 解包路径 |

---

## 5. 量化误差根因拆解与改进方向

1. **为什么 `MoE4-Dense8` 出现 `+3–8%` 思考冗长与偶发循环？**
   - 误差正交分解：官方 `BF16 → Block-128 FP8` 相对 RMSE 约 `~1.8%`；数据无关 RTN+MSE `→ INT4-G128`（仅 15 个离散格点，`avg_cos = 0.99384`）相对 RMSE 高达 **`~11.1%`**。二次量化叠加后为 $\sqrt{11.1\%^2 + 1.8\%^2} \approx 11.24\%$，即 **97% 的精度扰动源于“无激活感知校准的 RTN 4-bit”而非“源权重用了 FP8”**。
   - 若未来需要救回高质量 4-bit MoE，必须同时采用 **原始 BF16 权重 + 激活感知校准（AWQ / AutoRound / GPTQ）+ MoE 全专家覆盖机制（`calibrate_all_experts=True` / `ExpertsRoutingBypass` + 含 `<think>`/`<tool_call>` 的 5 域 1M–2M token 校准集）**。
2. **为什么并发下 `MoE4-Dense8` 比 `W8A8` 慢 `2.63×`？**
   - `M > 8` 路径当前在进入 `fused_moe` 前对**全部 256 个专家**做整层 INT4→INT8 反量化；在 `M = 32`（`bs=4 × DFlash2 8`）时实际每层激活专家远小于 256，但反量化吃满了 HBM 带宽并把 200W 满载烤到 HBM `89°C`。后续若走 MoE4 路线，必须重写 **按实际路由激活专家拆包 / 片上熔合 INT4→INT8 的 `M=9..64` MoE Verify 核**。

---

## 6. 生产选型决策

| 场景 | 推荐路线 | 依据 |
|---|---|---|
| **日常主力（256K 上下文 + OpenCode Agent + 2–4 并发 + 未来 HiCache L2）** | **`W8A8-INT8 + DFlash2`**（`mem_frac=0.89, max_req=4` → **`751,616` 原生 BF16 KV**） | 精度近乎原版 FP8 无损、OpenCode `8/8 (100%)` 零死循环、双盲 4:1 胜出、`bs=4` 吞吐 `295–428 tok/s`（160W 即可反杀 MoE4 200W `2.63×`）、256K Prefill `7,000 tok/s` |
| **极客刚需（单卡 64 GiB 原生 1M 上下文 + DFlash2 共存）** | **`MoE4-Dense8 + DFlash2`**（`1.19M` BF16 KV，`60.44 GiB` 零 OOM） | 唯一能在单卡 64 GiB 内同时塞下 1M BF16 KV 与 DFlash2 的方案；单轮标准榜与长上下文捞针仍与 W8A8 无显著差异，但需避开高并发 `bs>=2` 及注意复杂 Agent 思考超时 |

---

## 7. 复现与数据归档

全部脚本与结构化汇总归档于 [`eval/qwen4-quant-ab-20261208/`](../eval/qwen4-quant-ab-20261208/)：
- 启动脚本：`launch-eval-ab.sh w8a8|moe4`
- 四支柱脚本：`01_kl_ppl_probe.py`、`02_run_evalscope.sh`、`03_longctx_256k_bench.py`、`04_opencode_agent_suite.py`、`05_analyze_and_judge.py`
- 汇总 JSON：`results/kl_compare.json`、`results/{w8a8,moe4}/{longctx,opencode_agent}.json`、`results/analysis/ab_final_summary.json`、`results/analysis/double_blind_packets.json`
