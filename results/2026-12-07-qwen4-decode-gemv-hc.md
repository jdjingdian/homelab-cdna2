# Qwen4 decode：Triton GEMV A/B + HC decode + DFlash 可行性（160W，2026-12-07）

单请求、无 MTP、`max_num_seqs=1`、cudagraph、**160W**。前置基线：200W 非投机
decode 84.00 tok/s（实验 #20）。本文件记录 160W 下的 Triton decode GEMV A/B、
HC decode 微基准，以及 DFlash2/MTP 可行性评估（只评估，不实现）。

## 结论

- **Triton decode GEMV 不采纳（<1%）**。严格 1 ulp 门下原 7 个 shape 有 4 个
  超限（详见下表），最终只保留 3 个小 shape；同温 A/B decode **79.99 → 80.30
  = +0.39%**（<1%）。启动脚本改为**显式 `VLLM_QWEN4_TRITON_GEMV=0`**（模块默认
  是 on，必须显式写）。
- **HC decode 无收益**：`combine_norm` / `gate_mix` / `hc_silu` 的所有 M=1 变体
  都 ≥ 现 kernel（fused 单 program 版在 decode 反而慢 20–50%），不改。
- **160W decode 基线**：同场 off 臂 3-run median **79.99 tok/s**
  （`(ct-1)/(total-ttft)`；`decode_all` 80.62）。早先 81.43 的样本在更冷
  （51–59°C）时取得，后半场同配置已漂到 80.0，**跨小时绝对值不可比**。
- **DFlash2 当前不可接**：vLLM 0.33 只有 Qwen3 的 DFlash/DFlash2 draft，
  Qwen4 没有 target hidden-state taps；SGLang 的 hyl64 fork 能跑 DFlash2，
  但只验证过 Qwen3.8-27B，不含 Qwen4。**MTP 是唯一低风险投机路径**
  （同一 checkpoint 已含 1,565 个 `mtp.*` 权重，`Qwen4ExpMTP` 已注册）。
- 建议：**先完成非投机 decode，再考虑 MTP**；不要现在切 DFlash2。切投机后
  M=1 专用优化（本 GEMV、MoE `"1"` tile、QSA 1-row）在 verify 的 M=D+1 下
  全部失效，必须在 M=2..8 重新调。

## 1. Triton GEMV：verify（独占 GPU，160W）

`verify_triton_gemv.py`（5 seed，浮点 ULP 公式）+ 自写整数 bf16 ULP 检查
（500 seed，`ordered()` 表示值距离，权威）。后两列是原始表（7 shape）的结果。

| shape (N×K) | 用途 | 原 cfg (BN,BK,w) | 5-seed 速度 | 5-seed float ulp | 500-seed 精确 ulp | 处置 |
|---|---|---:|---:|---:|---:|---|
| 64×2048 | GDN in_proj_ba | 1,512,1 | 1.04–1.05× | 0.00 | **1**（1 元素） | 保留 |
| 256×2048 | MoE router | 1,2048,4 | 1.04–1.05× | 0.00 | **1**（8 元素） | 保留 |
| 272×8192 | HC down+inject | 1,2048,2 | 1.05× | 1.00 | **4**（1 元素） | **移除**（500-seed 内 ≤1 ulp 的配置都 ≤0.87×） |
| 640×2048 | indexer index_qk | 1,2048,1 | 1.06× | 1.00 | **2**（1 元素） | **移除**（唯一 ≤1 ulp 配置 1.00×） |
| 2048×512 | shared-expert down | 1,512,1 | 1.07× | 0.00 | **1**（10 元素） | 保留 |
| 2048×4096 | GDN out / QSA o | 1,2048,2 | 1.03× | 1.00\* | **2–24**（200/500 seed，无配置 ≤1） | **移除** |
| 8192×256 | HC up | 8,256,2 | 1.29–1.30× | 1.00\* | **2**（500 seed，无配置 ≤1） | **移除** |

- `*` 原 verify 打印 BAD 是浮点公式在 `worst==1.0` 边界的比较误差；真正的问题是
  大 seed 扫描下少数**近零抵消输出**（如 2048×4096 的 `8.1e-6 vs 9.5e-6`，
  abs 1.4e-6）会出现 >1 ulp。整数 ULP 是标准“可表示值距离”，不受该公式影响。
- 对 2048×4096 / 8192×256 做了 90/30 组配置 × 500 seed 扫描，**没有任何配置**
  能同时“快于 wvSplitK 且 ≤1 ulp”。272×8192 / 640×2048 有 ≤1 ulp 配置但分别
  只有 0.87× / 1.00×，没有收益。
- 最终部署表 = {64×2048, 256×2048, 2048×512}，全部 500-seed 精确 **max 1 ulp、
  0 元素 >1**，隔离速度 1.05× / 1.04× / 1.07×。模块标记全部改为 `1`
  （原 `0` 只在 5 seed 下逐位，500 seed 各有 1–10 个 1-ulp 元素）。

## 2. 160W 端到端 A/B（2K prompt / 128 out / greedy）

`(completion-1)/(total-ttft)`，3-run median。**off→on→off** 三段（中途重启两次）。

| 臂 | 时间/温度 | run1 | run2 | run3 | median | decode_all |
|---|---|---:|---:|---:|---:|---:|
| GEMV off（首测） | 12:2x，51→59°C | 81.59 | 81.43 | 81.36 | **81.43** | 82.07 |
| GEMV on（3 shape） | 12:4x，63°C | 80.43 | 80.30 | 80.08 | **80.30** | 80.93 |
| GEMV off（回退复测） | 12:5x，60–61°C | 80.14 | 79.99 | 79.86 | **79.99** | 80.62 |

- 首测 off 比 on 高 1.4%，但**回退后的 off 同样段落**：同温 on vs off2 =
  **80.30 vs 79.99（+0.39%）**。差异来自机器漂移（同配置半小时内漂 ~1.4%），
  不是 GEMV。按 ≥1% 门限 → **不采纳**。
- on 臂 runtime log 确认 `Qwen4 Triton decode GEMV active: 3 shapes, env=1`；
  KV **1,137,527** 不变；`/health` 200；dmesg fault 0。

**32K prefill sanity**（n>1，不走 GEMV）：

| 臂 | run1 | run2 |
|---|---:|---:|
| off（首测，59°C） | 6,083 | 6,174 |
| on（63°C） | 6,017 | 6,106 |

两者都在同一温度漂移带内；GEMV 只 gate `n==1`，prefill 路径未改，**无回退**。

## 3. HC decode 微基准（M=1，独占 GPU）

`bench_hc_decode.py`：当前 kernel vs decode 变体（fused 单 program / 不同 tile/warps）。

| kernel | 当前 | 最快替代 | 数值 | 结论 |
|---|---:|---:|---|---|
| `_hc_combine_norm`（branch） | **21.12 µs** | fused 25.28–32.32 µs | 全部**逐位相等** | 现 kernel 最优 |
| `_hc_combine_norm`（shared） | **23.84 µs** | fused 25.60–32.16 µs | 逐位相等 | 现 kernel 最优 |
| `_hc_gate_mix` | **23.36 µs** | 23.52 µs（blk512/w4） | 逐位相等 | 无收益 |
| `_hc_silu`（DIM=256） | **19.52 µs**（w4） | 19.68–20.00 µs | 逐位相等 | 无收益 |

= decode 的 HC 没有 ≥1% 单项；`FAST` 的 fused 版是 **prefill** 优化，在 decode
（grid (1,4)）反而更慢。**不改代码**。

## 4. DFlash2 / MTP 可行性（不实现）

### vLLM 0.33（`0.33.0rc1.dev229+g3966924d5`）

- **MTP 已具备**：`SpeculativeMethod` 含 `qwen4_exp_mtp` / `mtp`；registry
  `Qwen4ExpMTP → vllm.models.qwen4_exp`（ROCm 用 `amd/mtp.py`）；
  checkpoint 有 **1,565 个 `mtp.*` 权重**（W8A8 转换已含 MTP experts）。
  `mtp_num_hidden_layers=1`、`mtp_use_dedicated_embeddings=False`。
  启动参数即 `--speculative-config '{"method":"mtp","num_speculative_tokens":N}'`，
  **不需要独立 draft checkpoint**（复用目标模型）。
- **DFlash/DFlash2 只有 Qwen3**：`method="dflash"` + 通用 `DFlashSpeculator`
  （Triton selector/cache），`DFlash2Speculator` 也在；registry
  `DFlash2DraftModel → qwen3_dflash2 (DFlash2Qwen3ForCausalLM)`、`DFlashDraftModel
  → qwen3_dflash`。**没有 Qwen4 的 DFlash draft 类**。
- **Qwen4 没有 target taps**：DFlash draft 的输入是目标模型若干层
  （`dflash_config.target_layer_ids`，EAGLE3 风格 aux hidden states）的拼接；
  Qwen4 模型代码没有 `SupportsAuxHiddenStates` / `aux_hidden_states` /
  `target_layer_ids` 实现（grep 仅命中 MTP 自身的 hidden-state 传递）。
- **draft 是独立 checkpoint**（`load_dflash_model`），且 DFlash2 draft 自带
  grouped-conv（`conv_kernel_size`/`taps`/`group_size`）；RadixArk 的
  `Qwen4-35B-A3B-Dflash2` 是 **SGLang 格式、官方验证 NVFP4 + GB300**，
  不是 W8A8/gfx90a。
- 非因果 attention：ROCm 的 `ROCM_ATTN` / `ROCM_SEGMENTED_ATTN` / `TRITON_ATTN`
  声明 `supports_non_causal`，但 DFlash draft 在这套 Qwen4/QSA 栈上从未验证。

**结论**：DFlash2 现在接不上。前置条件：(1) Qwen4 target hidden-state taps
（19/23/27/31/35 层式）；(2) Qwen4 DFlash draft 模型类或移植 SGLang/hyl64
speculator 接口；(3) draft checkpoint 转换 + W8A8 量化；(4) 非因果 attention
后端在 gfx90a 的验证；(5) M=D+1 重调。MTP 不满足这些条件中的任何一条
（同一 checkpoint、已注册、复用 Qwen4 backbone）。

### SGLang 现状（VM 上实际存在的）

- `/opt/sglang-venv`：sglang **0.5.10.post1**；`/opt/sglang-hyl64-site`：
  hyl64 fork **0.5.18**（transformers 5.12.1）。**不是 0.5.23**。
- hyl64 树里 **没有 Qwen4 模型实现**（`srt/models/` grep 无 qwen4）。
- DFlash2 在该 fork 上**能跑**，但跑的是
  `Qwen3.8-27B AWQ INT4 + incoai-Qwen3.8-27B-DFlash2-draft`
  （`speculative_algorithm=DFLASH`、block_size 8、8 draft token、draft attention
  triton）。日志 accept：269 tok **5.72（rate 0.68）**、~1K tok **2.45**、
  4.6K tok **1.60（rate 0.09）**——**长上下文 accept 明显衰减**。
- 另一份 `sglang-hyl64-dflash.log` 是把 `DFlash2DraftModel` 当 transformers
  checkpoint 直接加载，失败（`not registered in Transformers`），属于用法错误。
- 与历史结论一致：SGLang 上游/hyl64 分支都无 Qwen4；RadixArk 的 Qwen4
  DFlash2 是另一套栈，未采用。

### 优化 carryover（切投机后哪些还有效）

| 类别 | MTP（Qwen4 backbone） | DFlash2（Qwen3 draft） |
|---|---|---|
| prefill（union/indexer/MoE Tuned/TunableOp/actquant/HC FAST） | **100%**（投机只改 decode；KV 池会因 draft/state 变小） | **100%**（目标侧不变；draft 是独立模型） |
| decode 通用：TunableOp | 新 M=D+1 shape 未覆盖 → `Default` 回退，不回归但不调优 | 同 |
| decode 通用：HC/actquant/PLE/权重布局 | 目标 + draft 都复用 Qwen4 block → **carryover** | 目标侧 carryover；Qwen3 draft 不适用 |
| decode M=1 专用：Triton GEMV | **失效**（`n==1` gate，verify 是 M=D+1） | 失效 |
| decode M=1 专用：MoE `"1"` tile | **失效/需重调**（M=2..8 仍会最近邻命中 `"1"` entry 但非最优） | 需重调（若 draft 也有 MoE） |
| decode M=1 专用：QSA 1-row（`partial_warps=2`，`base_programs<=8`） | 需按 M=D+1 重验/重调 | 目标 verify 侧同样需要 |
| decode M=1 专用：indexer 1-row scorer / top-k / expand | 需按 M=D+1 重调 | 同 |
| QSA `_qsa_sparse_paged_gqa_splitk` tile（BN16/splits64） | M=D+1 行数变化 → 重调 | 同 |

### 建议顺序

1. **先完成非投机 decode**（本循环继续）。它给出无 MTP 基线，且 prefill/通用
   decode 优化在投机后仍然有效。
2. 若转投机，**先试 MTP**（N=1→2→3），不要现在上 DFlash2。MTP 用同一
   checkpoint，只需去掉上次失败的 `index_share_for_mtp_iteration` 和
   `draft_lm_head_quantization=fp8`。
3. 切 MTP 后按 **M=D+1** 做一轮专用重调（MoE tile、QSA sparse、indexer、
   TunableOp 新 shape）。当前 M=1 的 GEMV/1-row 成果不会自动 carryover。
4. DFlash2 只有在完成 taps + Qwen4 draft 移植 + checkpoint 转换后才值得评估；
   当前投入产出比远低于 MTP。

## 5. 回退与运维

- **最终部署**：`start-qwen4-160w.sh` 显式 `TRITON_GEMV=${TRITON_GEMV:-0}`，
  即 `VLLM_QWEN4_TRITON_GEMV=0`；模块默认 on 但只剩 3 个已验证 shape。
- 备份：venv `qwen4_triton_gemv.py.bak.20261207-gemvab`、
  `start-qwen4-160w.sh.bak.20261207-gemvab`。
- 回退到 7-shape：`cp qwen4_triton_gemv.py.bak.20261207-gemvab
  .../qwen4_triton_gemv.py` + `TRITON_GEMV=1 ./start-qwen4-160w.sh`。
- 服务状态（收尾）：GEMV **off**，`/health` **200**，160W，KV **1,137,527**，
  dmesg fault **0**，GPU 锁已释放。
- 测量教训：160W 下同一配置半小时内可漂 **~1.4%**；A/B 必须 off→on→off
  或严格温度对齐，不能拿不同时段的绝对值比（本次首测 off 81.43 与回退 off
  79.99 是同一配置）。

## 文件

| 位置 | 内容 |
|---|---|
| `patches/qwen4_triton_gemv.py` | 最终 3-shape 模块（与 venv 同 md5 `01626167`） |
| `patches/qwen4-triton-gemv/utils-gemv-dispatch.diff` | `rocm_unquantized_gemm_impl` 的 dispatch 插入 |
| `patches/qwen4-triton-gemv/start-qwen4-160w-gemv.diff` | 启动脚本显式 env（默认 0） |
| `scripts/verify_triton_gemv_exact_ulp.py` | 500-seed 整数 bf16 ULP 检查 |
| `/home/magicdian/bench_qwen4_decode.py` | 2K/128 decode A/B（3-run median） |
| `/home/magicdian/bench_hc_decode.py` | HC decode 微基准 |
