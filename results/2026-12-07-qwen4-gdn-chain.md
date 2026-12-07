# 2026-12-07 Qwen4-35B-A3B — GDN 全链路优化（实验 #9 / 台账 5b）

## 一句话结论

在 160W 生产配置下 GDN 全链路 = **885 ms / 10.6%**（6-chunk 窗口）。AITER 的 GDN 融合 prefill
在 venv 里可用（gfx90a 无架构限制），但**整链替换更慢**（默认配置 0.80×；开
`GATED_DELTA_RULE_TRITON_AUTOTUNE=1` 后 1.05×，因为 `h_opt_vk` 比 FLA 慢 9%）。
把 AITER 的 **fused cumsum+KKT / fused solve+recompute_w_u** 接到 FLA 链上（自定义
`wu_token_major`，w/u 位相等）+ 三项 tile 调优（`chunk_fwd_o` BV=128、`recompute_w_u`
BK/BV=128、`causal_conv1d` BM32/BN512/w2，全部**逐位相等**），GDN chunk 链 **3.35 → 2.97 ms
（1.13×）**。同场 160W E2E **32K +0.82% / 256K −0.2%（噪声）**，未过 1% 门限 →
**按规则回退**；代码全部 env-gated、默认关，补丁留档。

## 1. 环境与 profile

| 项 | 值 |
|---|---|
| GPU | MI210 PF，gfx90a，64GB HBM，**160W**（未改） |
| 服务 | 1M profile，chunk 8192，0.95，union(Triton build)+indexer(paged BN128)+MoE tuned JSON+TunableOp CSV |
| profile | `--profiler-config` + `POST /start_profile {"delay_iterations":25,"max_iterations":6}`，256K(16 tok)，`analyze_torch_trace.py` |
| 窗口 | 6 个 prefill chunk（256K 的 chunk 26–31），8,346.5 ms，13,890 kernel |

窗口分组（与实验 #7 一致，复测确认）：

| 组件 | 时间 | 占比 |
|---|---:|---:|
| dense GEMM | 2938.7 ms | 35.2% |
| MoE (int8) | 1864.7 ms | 22.3% |
| QSA union | 1587.9 ms | 19.0% |
| 其它 | 559.7 ms | 6.7% |
| hc | 419.3 ms | 5.0% |
| top-k | 285.3 ms | 3.4% |
| **GDN 全链路（见下表）** | **885.2 ms** | **10.6%** |

GDN 逐 kernel（180 次 = 30 个 GDN 层 × 6 chunk）：

| kernel | 总时间 | 每次 |
|---|---:|---:|
| `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | 224.67 ms | 1.248 ms |
| `chunk_fwd_kernel_o` | 175.16 ms | 0.973 ms |
| `_causal_conv1d_fwd_kernel` | 145.91 ms | 0.811 ms |
| `recompute_w_u_fwd_kernel` | 125.90 ms | 0.699 ms |
| `_fused_post_conv_kernel` | 73.10 ms | 0.406 ms |
| `merge_16x16_to_64x64_inverse_kernel` | 51.35 ms | 0.285 ms |
| `chunk_scaled_dot_kkt_fwd_kernel` | 47.27 ms | 0.263 ms |
| gated-RMS (torch.compile) | 41.80 ms | 0.232 ms |

（`chunk_local_cumsum_scalar` 约 7 ms 落在 “other”。）

## 2. AITER 评估（gfx90a）

- venv 的 AITER 带完整 GDN prefill 融合：`fused_cumsum_kkt`、`fused_solve_tril_recompute_w_u`、
  `chunk_gated_delta_rule_fwd_h_opt_vk`、`chunk_fwd_o_opt_vk`（`_is_unsupported_gfx12_runtime`
  只排除 gfx12，gfx90a 可用）。vLLM 0.33 的 `gdn_prefill_backend` 在 ROCm 只解析到
  `triton`/`aiter_flydsl`，而 `aiter_flydsl` 要 MI3xx（`on_mi3xx()`）→ **没有现成开关**。
- 单层真实 shape（T=8192, Hg=16, H=32, K=V=128, bf16）微基准：

| 链 | 时间 | 相对 FLA |
|---|---:|---:|
| FLA（cumsum+kkt+solve+rw+h+o） | 3.342–3.352 ms | 1.000× |
| AITER `chunk_gated_delta_rule_fwd_opt_vk`（默认配置，autotune 关） | 4.159 ms | 0.804× |
| AITER opt_vk（`GATED_DELTA_RULE_TRITON_AUTOTUNE=1`） | 3.171 ms | **1.054×** |
| AITER opt（K,V 状态布局） | 3.831–4.466 ms | 0.87× |

AITER 逐阶段（autotune 开）对 FLA：

| 阶段 | FLA | AITER | 结论 |
|---|---:|---:|---|
| cumsum + KKT | 0.305 ms | **0.251 ms** | 快 18% |
| solve_tril + recompute_w_u | 0.998 ms | **0.764 ms**（fused 路径；split 1.081） | 快 23% |
| hidden state | **1.046 ms** | 1.135 ms | 慢 9% |
| output | 1.031 ms | **0.888 ms** | 快 14% |

- 数值：`use_exp2=False` 时 AITER 整链与 FLA **逐位相等**（o、final_state maxabs 0）；
  `use_exp2=True` 为 1–2 bf16 ulp（o maxabs 1.2e-4，state 1.1e-3）。
- 结论：**全链替换不划算**（h 变慢）。采用折中：只把 AITER 的 **prepare 对**接进 FLA 链。

## 3. 采用的改动（全部 env-gated，默认关）

### 3.1 AITER fused prepare → FLA 链（`VLLM_GDN_AITER_PREP=1`）

`chunk.py: chunk_gated_delta_rule_fwd` 增加分支：

```
g_hm, A = fused_chunk_local_cumsum_scaled_dot_kkt_fwd(k, beta, g, cu_seqlens, use_exp2=False)
w, u   = fused_solve_tril_recompute_w_u(A, k, v, beta, g_hm, cu_seqlens,
                                        use_exp2=False, execution_mode="fused",
                                        wu_token_major=True)
g = g_hm.transpose(1, 2).contiguous()      # 1 MB，~5 µs
# 之后仍走 FLA 的 chunk_delta_h / chunk_fwd_o
```

- 给 AITER `fused_solve_tril_recompute.py` 增加了 `wu_token_major` 参数：同一个 kernel，
  仅改变 w/u 的 **store offset/行 stride** 与分配形状 → 输出 `[B,T,H,K]`（FLA 布局），
  避免 64 MB×2 的额外 transpose；`use_split` 在该模式下强制关（split kernel 不实现）。
- 必须 `use_exp2=False`（位相等）；`execution_mode="fused"`（NT=128 时默认会走 split，
  而 split=1.081 ms 比 FLA 的 0.998 还慢）。
- 需要 `GATED_DELTA_RULE_TRITON_AUTOTUNE=1`：AITER 的 GDN 家族默认只跑默认配置，
  h_opt 默认配置很差（4.16 vs 3.17 ms）。开启后首次 warmup 自动调优并缓存。
- `g`/`A`（raw KKT）/`w`/`u` 与 FLA **逐位相等**（maxabs 0）。

### 3.2 tile 调优（`VLLM_GDN_TUNE=1`）

| kernel | 原 | 新 | 加速 | 质量 |
|---|---|---|---:|---|
| `chunk_fwd_o` | AMD 上 `BKV_LIST=[32,64]`（`check_shared_mem()` 为假） | HIP 下 `[64,128]`；实测最优 BK64/BV128/w4/s2 = 0.811 ms（autotune 旧=1.005） | **1.24×** | 逐位相等 |
| `recompute_w_u` | BK=BV=64（0.660 ms） | BK=BV=128/w4/s3 = 0.621 ms | 1.06× | 逐位相等 |
| `causal_conv1d` | BLOCK_M=8, BLOCK_N=256, w4（0.890 ms） | BLOCK_M=32, BLOCK_N=512, w2（0.772 ms） | 1.15× | 逐位相等 |
| `chunk_gated_delta_rule_fwd_h` | autotune BV[32,64]×w[2,4]×s2 | 已扫描：BV64/w4/s2 = 1.028 就是最优 | — | — |
| `_fused_post_conv` | BT16/w4/s2（0.457） | 扫描 BT8…64/w2…8：最好 0.443（BT8/w4/s2），噪声内 | — | — |

- `causal_conv1d` 的 `BLOCK_M` 变 32 需要 metadata 的 `nums_dict` 同时包含 32：
  `compute_causal_conv1d_metadata` 的 `for BLOCK_M in [8]` → `[8, 32]`。
- FLA 链微基准汇总：**3.350 → 3.104（3.1，o+rw_u）→ 2.971（3.1+3.2，+aiter prep，autotune 开）
  = 1.13×，每 layer-chunk 省 0.38 ms（×180 ≈ 68 ms/6-chunk 窗口）**。

## 4. 同场 E2E A/B（160W，各重启一次）

启动脚本新增 `GDN_TUNE / GDN_AITER_PREP / GDN_AITER_AUTOTUNE`（默认全 0 = 原行为）。
A = 全 0；B = 1/1/1。

32K（32 output，括号为起始 HBM）：

| arm | run1 | run2 | run3 | run4 | run5 | 热中位 |
|---|---:|---:|---:|---:|---:|---:|
| A 原实现 | 5838.2 (71°C) | 6012.0 (74) | 5986.4 (75) | — | — | **5986** |
| B GDN 调优 | 5213.1 (73)¹ | 6049.5 (75) | 6037.6 (76) | 6035.1 (76) | 6013.0 (77) | **6035** |

¹ B 的 run1 是新 kernel 的首次编译/JIT（AITER autotune），不计入热中位。
→ **+0.82%**（B 的 4 个热样本 6013–6050 全部高于 A 的 2 个 5986–6012）。

256K（16 output）：

| arm | run1 | run2 | 中位 |
|---|---:|---:|---:|
| A 原实现 | 5448.7 (75°C) | 5327.9 (84) | **5388** |
| B GDN 调优 | 5415.3 (79) | 5336.2 (85) | **5376** |

→ **−0.2%**（噪声内；按起始温度对齐 A 5449@75 vs B 5415@79 为 −0.6%，同样无正收益）。

**判据：32K +0.82%、256K ≈0 → <1%，按规则回退。**（与实验 #7 的 hc 一样，kernel 侧
−1.0~1.2% 窗口只换来 ~0.8% E2E。）

## 5. 质量门

| 检查 | 结果 |
|---|---|
| AITER fused cumsum+KKT vs FLA | `g_cumsum` maxabs **0**；`A_raw` maxabs **0**（逐位相等） |
| AITER fused solve+recompute（token-major）vs FLA | `w`/`u` **逐位相等**，maxabs 0；形状 `[1,8192,32,128]` stride `(33554432,4096,128,1)` |
| 整链（prep on）vs FLA | `o`、`final_state` **逐位相等**（maxabs 0）；返回的 `A` 为 pre-solve 的 raw KKT（vLLM 不使用该返回值） |
| `chunk_fwd_o` BV=128 | 对 BV=64 参考 **maxabs 0** |
| `recompute_w_u` BK/BV=128 | **逐位相等** |
| `causal_conv1d` BM32/BN512/w2 | 对 BM8/BN256/w4 **逐位相等**（收敛 conv_state 后比较） |
| `_fused_post_conv` 扫描各配置 | 全配置对 BT16/w4/s2 **逐位相等**（未改，无收益） |

无 token 级回归风险：所有采纳项在算子级逐位相等，整链 o/state 也逐位相等。

## 6. 回退 / 启用

- 生产已回退：启动脚本 `GDN_TUNE=0 GDN_AITER_PREP=0 GDN_AITER_AUTOTUNE=0`（默认值）；
  代码侧 `VLLM_GDN_TUNE` / `VLLM_GDN_AITER_PREP` 默认 **0**，未改任何原有行为。
- 启用（实验）：
  `GDN_TUNE=1 GDN_AITER_PREP=1 GDN_AITER_AUTOTUNE=1 /home/magicdian/start-qwen4-160w.sh`
- 单独启用 tile 调优：只设 `GDN_TUNE=1`（约 +0.5% 量级，未单独 A/B）。
- 源文件备份（VM）：
  `chunk.py|chunk_o.py|wy_fast.py.bak.20261207-gdntune`、
  `causal_conv1d.py.bak.20261207-gdntune`、`v1/attention/backends/utils.py.bak.20261207-gdntune`、
  aiter `fused_solve_tril_recompute.py.bak.20261207-gdntune`、
  `start-qwen4-160w.sh.bak.20261207-gdntune`。

## 7. 风险 / 注意

- **AITER autotune 成本**：`GATED_DELTA_RULE_TRITON_AUTOTUNE=1` 时首次 warmup 会编译/基准
  约 20 个配置（ARM 上 run1 32K 5213 vs 热 6049，即首次多付 ~0.9 s）；配置缓存在
  `~/.triton` 与 AITER 的 tuned-config 目录，重启后不再付。
- **AITER prepare 的 chunk-index 构建**是 `@tensor_cache`（按 cu_seqlens 张量身份）；vLLM
  每 step 重建 `prefill_query_start_loc` → 每 chunk 一次 `.tolist()`（不是每层），可忽略。
- **AITER token-major patch 依赖** kernel 内的 `bos/H/T_flat` 语义：只对 B=1 flat
  varlen 验证过（当前服务形态）；多序列拼接场景需要重新验证（未测）。
- 本实验调试中曾用错误的 w/u 分配（head-major buffer + token-major store）跑离线
  微基准，触发一次 illegal memory access（03:35，dmesg +98 行）；修正后所有微基准与
  服务均正常。**该错误版本从未加载进服务**（服务在修复后才启动）。
- 未改 160W；未动 union/indexer/MoE JSON/TunableOp CSV；GPU 锁已释放。

## 8. 服务状态（实验结束）

- 生产：union+indexer + Triton union build + MoE tuned JSON + TunableOp CSV，chunk 8192，
  1M，0.95，**160W**；`/health` 200；`GPU KV cache size: 1,137,527`。
- 复测（回退后）：32K **5764.8 @73°C（冷）/ 5994.0 @75°C（热）**，与 arm A（5986–6012）一致。
- `dmesg` amdgpu fault/error 计数 **168**，在本实验服务启动/复测前后不变
  （其中 70 为本实验前基线；98 为上述 03:35 离线错误微基准产生，非服务）。
- GPU 锁已释放。

## 9. 产物

- `patches/gdn-tune/` — 全部改动文件 + diff：
  `qwen4-gdn-tune-chunk.{py,diff}`（AITER prepare 分支）、
  `qwen4-gdn-tune-chunk_o.{py,diff}`（BV=128）、
  `qwen4-gdn-tune-wy_fast.{py,diff}`（BK/BV=128）、
  `qwen4-gdn-tune-causal_conv1d.{py,diff}`（BM32/BN512/w2 + env 开关）、
  `qwen4-gdn-tune-attn-utils.{py,diff}`（metadata BLOCK_M [8,32]）、
  `qwen4-gdn-tune-aiter-fused-solve.{py,diff}`（`wu_token_major`）、
  `qwen4-gdn-tune-start-qwen4-160w.sh` / `qwen4-gdn-tune-start-script.diff`
- 脚本（`patches/`）：`bench_gdn_aiter.py`（FLA vs AITER 全链+阶段）、
  `bench_gdn_tiles.py`（h/o/rw_u tile 扫描）、`bench_gdn_conv.py`（conv1d/post_conv 扫描）、
  `verify_gdn_tune.py`（位相等 + 计时）、`apply_gdn_tune.py`/`gate_gdn_tune.py`/`revert_gdn_defaults.py` 等一键补丁脚本。

## 10. 复现

```bash
# 单层微基准（FLA vs AITER，autotune 关/开都跑一次）
GATED_DELTA_RULE_TRITON_AUTOTUNE=1 ./vllm033/bin/python bench_gdn_aiter.py
./vllm033/bin/python bench_gdn_tiles.py          # SKIP_RW=1 跳过 rw 扫描
./vllm033/bin/python bench_gdn_conv.py
# 位相等 + 链计时
GATED_DELTA_RULE_TRITON_AUTOTUNE=1 ./vllm033/bin/python verify_gdn_tune.py
# E2E
GDN_TUNE=0 GDN_AITER_PREP=0 GDN_AITER_AUTOTUNE=0 ./start-qwen4-160w.sh   # arm A
GDN_TUNE=1 GDN_AITER_PREP=1 GDN_AITER_AUTOTUNE=1 ./start-qwen4-160w.sh   # arm B
```
