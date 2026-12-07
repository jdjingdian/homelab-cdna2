# 2026-12-07 Qwen4-35B-A3B — elementwise / norm / quant 融合（实验 #17，200W）

## 一句话结论

200W 真实 profile 下，非 dense/MoE/union/GDN 的 elementwise 桶共 **485.6 ms / 7.4%**（窗口
6.60 s），其中最大的是 MoE 的三个 elementwise：`moe_sum_vec` 54.8 ms、`silu_and_mul`
53.5 ms、`_per_token_quant_int8` 43.8 ms（另外 34.7 ms 的 gated-RMS 属于已判负的 GDN）。
把 **SiLU-and-mul + per-token int8 量化** 合成一个 Triton kernel（**逐位相等**：int8/scale
全 0 diff，含服务内 `FUSED-CHECK`）后，同场 200W A/B：**256K +0.47%**、32K +0.74%。
按目标指标 256K <1% 门限 → **未采纳、回退**；代码保留且默认关
（`VLLM_QWEN4_FUSED_MOE_ACTQUANT=0`）。该方向的剩余空间被切得很碎（单项均 <0.2%），
单独立项过不了 1%。

## 1. 环境与 profile 方法

| 项 | 值 |
|---|---|
| GPU | MI210 PF，gfx90a，64GB HBM，**200W**（`Max Graphics Package Power 200.0`，全程未改） |
| 服务 | 1M profile，chunk 8192，0.95，union（Triton build）+ indexer（paged BN128）+ MoE tuned JSON（7392/676 BM64/BM32）+ TunableOp CSV（TUNING=0） |
| torch / ROCm | 2.13.0+git733fca1 / ROCm 7.2.4 |
| profile | `PROF=1` 启动（`--profiler-config {"profiler":"torch","torch_profiler_dir":"/tmp/vllm-prof17"}`），`POST /start_profile {"delay_iterations":25,"max_iterations":6}`，跑 256K（16 tok）后 `stop_profile` |
| 窗口 | 6 个 prefill chunk（256K 请求尾段），GPU busy **6598.5 ms**，13,908 kernel |

profile 本身会让 TTFT 变慢（51.5 s vs 正常 37.4 s），只看 kernel 占比。

## 2. 200W profile

### 2.1 按组件（修正 analyzer 的重叠分组）

| 组件 | 时间 | 占比 | 说明 |
|---|---:|---:|---|
| dense BF16 GEMM（`Cijk_*`，扣除 indexer） | 1,881.5 ms | 28.5% | 含 QKV/O、HC down/up、shared expert、lm_head |
| fused MoE GEMM（int8 `fused_moe_kernel`） | 1,270.0 ms | 19.2% | 480 次（240 层调用 × w13/w2），2.50 ms/次 |
| QSA tile-union | 1,240.9 ms | 18.8% | 60 次（6 chunk × 10 层），20.7 ms/次 |
| GDN 组（chunk/conv/recompute/post/merge/kkt） | 502.8 ms | 7.6% | 另有 gated-RMS 34.7、GDN core 内 copy 16.9 |
| hyperconnection（`_hc_*`） | 383.2 ms | 5.8% | combine_norm 222.0 / gate_mix 150.4 / silu 9.4 |
| indexer GEMM（paged） | 511.9 ms | 7.8% | `_qsa_indexer_gemm_kernel` |
| indexer top-k（`topKPerRowDecode<512>`） | 231.7 ms | 3.5% | 700 次，0.331 ms |
| **其它（elementwise / quant / copy）** | **485.6 ms** | **7.4%** | 4,482 次调用，见 2.2 |
| int8 quant（`_per_token_quant_int8`） | 43.8 ms | 0.7% | 480 次（MoE a1 + a2） |
| indexer 辅助（prepare/expand/build） | 41.9 ms | 0.6% | |

> 注意：`act_and_mul` / `moe_sum` / `_per_token_quant_int8` / `moe_align_block_size` /
> `topkGating` / shared-expert 的 `sigmoid*mul` 虽然被 analyzer 归到 “other”，实际属于
> MoE 全链。把它们并回 MoE 后，MoE ≈ **22.7%**（与 160W profile 的 22.3% 一致）。

### 2.2 “其它” top（按 kernel 时间，已排除 dense / MoE GEMM / union / GDN 计算 / hc / indexer / top-k）

| # | kernel | 时间 | 调用 | 平均 | 归属 |
|---:|---|---:|---:|---:|---|
| 1 | `vllm::moe::moe_sum_vec_kernel<bf16,int,8,false>` | 54.78 ms | 240 | 0.228 ms | MoE 最终归约 |
| 2 | `vllm::act_and_mul_kernel<bf16, bf162, silu…>` | 53.45 ms | 240 | 0.223 ms | MoE 路由专家激活 |
| 3 | `_per_token_quant_int8` | 43.78 ms | 480 | 0.091 ms | MoE a1（输入）/a2（激活后） |
| 4 | `triton_per_fused__to_copy_add_mean_mul_pow_rsqrt_sigmoid_0` | 34.69 ms | 180 | 0.193 ms | **GDN gated-RMS（已判负，不碰）** |
| 5 | `__amd_rocclr_copyBuffer` | 29.49 ms | 510 | 0.058 ms | 60.5 MB×180 在 GDN core；30.3 MB×240 在 MoE compiled graph |
| 6 | `aten::mul`（`BinaryFunctor<bf16,bf16,bf16,MulFunctor<float>>`） | 17.84 ms | 240 | 0.074 ms | shared-expert `sigmoid(gate)*out` 的乘 |
| 7 | `triton_poi_fused_add_1` | 16.65 ms | 234 | 0.071 ms | PLE / residual add（compiled） |
| 8 | `triton_poi_fused_mul_silu_slice_0` | 14.72 ms | 240 | 0.061 ms | shared-expert `SiluAndMul`（torch.compile native） |
| 9 | `moe_align_block_size` | 14.31 ms | 240 | 0.060 ms | MoE 排序/对齐 |
| 10 | `topkGating<8,256,…>` | 13.45 ms | 240 | 0.056 ms | MoE top-k softmax |
| 11 | `_ple_conv_kernel` | 13.29 ms | 6 | **2.215 ms** | PLE 短卷积（每 chunk 1 次；`ple_layer_ids=[2]`） |
| 12 | `triton_poi_fused_mul_sigmoid_view_0` | 11.23 ms | 60 | 0.187 ms | QSA 层输出门控（每层每 chunk） |
| 13 | `triton_poi_fused_zeros_2` | 9.74 ms | 168 | 0.058 ms | 某 workspace 清零（compiled） |
| 14 | `at::native FillFunctor<bf16>` | 7.33 ms | 240 | 0.031 ms | `fill_`/清零 |
| 15 | `at::native sigmoid` | 2.71 ms | 240 | 0.011 ms | shared-expert gate |

其它零碎：`index_put/index` 7.0 ms、`direct_copy` 3.0 ms、`masked_fill` 2.1 ms、
`bitwise_not` 1.7 ms、`div_floor` 4.7 ms（QSA 元数据）、各 <1 ms。

**结论性观察**：`act_and_mul` 只有 **814 GB/s**（读 121 MB + 写 60.5 MB / 0.223 ms），
而同尺寸的 `per_token_quant_int8` 有 **1.33 TB/s**；这是唯一明显低效的 elementwise，
也是融合的主要收益来源。

## 3. 哪些是冗余/可融合

| 候选 | 现状 | 判断 |
|---|---|---|
| separate add + norm | 本模型层内没有标准 `fused_add_rms_norm`；HC 用 `_hc_combine_norm`（已判负方向），PLE 用 torch 编译的 add/rsqrt | 不动（hc 已判负） |
| MoE 激活 + 量化 | `_C::silu_and_mul` 写 bf16 → `_per_token_quant_int8` 再读 | **可融合，已实现（本实验）** |
| 激活/量化进 GEMM1 epilogue | per-row absmax 需要整行 512 列，GEMM 的 N-tile=128 看不到整行 | **不可行**（需要跨 tile 全局归约） |
| `moe_sum` 进 w2 epilogue | w2 按 expert 块写 `[token,8,K]`，同一 token 的 8 个 slot 落在不同 expert block；原子加会改归约顺序 | **不可行**（非结合律，无法 ≤1 ulp） |
| `moe_sum_vec` 换更快实现 | 54.8 ms / 272 MB ⇒ 1.19 TB/s，已接近带宽 | 最多 ~0.15% |
| shared-expert `sigmoid*out`（20.5 ms） | 两个 compiled kernel | 可合一个，~0.15% |
| shared-expert `mul_silu_slice`（14.7 ms） | torch.compile native | 已是融合核；down GEMM 是 bf16，无量化可并 |
| `_ple_conv`（13.3 ms，6 次） | 已在 kernel 内合并双 residual | 只剩 0.2%，且每 chunk 一次 |
| `triton_poi_fused_*` / copy / fill | compiled graph / allocator 行为 | 单项 0.1–0.25%，且牵连大 |
| gated-RMS（34.7 ms） | GDN 链路 | **已判负，不碰** |

即：唯一“低效且可安全融合”的是 MoE 的 **silu+mul → per-token int8 quant**。

## 4. 融合设计（bit-exact）

新 Triton kernel `_silu_and_mul_per_token_quant_int8_kernel`（grid = 行，一 program 一行）：

```
x1, x2 = 载入 gate_up 两半 (bf16 → fp32)
act    = bf16( silu_f32(x1) )        # 关键：silu 先舍入到 bf16
y      = bf16( f32(act) * x2 )       # 再乘、再舍入 —— 与 C++ act_and_mul 一致
absmax = max(|y|, 1e-10); scale = absmax/127
yq     = round_int8(y * (127/absmax))
```

**关键坑**：vLLM 的 `act_and_mul_kernel`（`T=float`，`packed_silu_kernel`）先把 SiLU
结果舍入到 IO dtype（bf16），再做乘法；若按“silu_f32 * x2 再舍入”会得到 **1 bf16 ulp**
差异（3.78M 元素里 1.03M 个不同，量化后 int8 差 ±1–2）。按上式则 **maxulp = 0、
int8 maxdiff = 0、scale maxdiff = 0**。

接入点（两处，均 env 门控，条件完全一致）：

- `fused_moe/experts/triton_moe.py`（modular `TritonExperts`，与已有 FP8
  `ops.silu_and_mul_per_block_quant` 同一分支结构）新增 `elif`；
- `fused_moe/fused_moe.py`（legacy `fused_experts_impl`）同一处 if/else。

条件：`activation==SILU`、`use_int8_w8a8`、`per_act_token_quant`、`block_shape is None`、
`a2_scale is None`、bf16、contiguous、无 LoRA、无 clamp。任一不满足自动走原路径。

环境开关：`VLLM_QWEN4_FUSED_MOE_ACTQUANT`（**默认 0**），启动脚本变量 `ACTQUANT`。
额外调试开关 `VLLM_QWEN4_FUSED_MOE_ACTQUANT_CHECK=1` 会在服务内同时跑参考路径并打印
`FUSED-CHECK`。

## 5. 数值 / 质量

### 5.1 算子级（真实 shape + 边界）

与 `torch.ops._C.silu_and_mul` + `per_token_quant_int8`（以及
`moe_kernel_quantize_input(..., torch.int8, per_act_token=True, None)`）对比：

| 用例 | int8 maxdiff | 不同元素 | scale maxdiff |
|---|---:|---:|---:|
| 59136×1024，randn×0.01 / ×3 / ×30 | 0 | 0 | 0 |
| 7392 / 2112 / 980 / 3 / 1 行 ×1024 | 0 | 0 | 0 |
| 1000×512（d=256） | 0 | 0 | 0 |
| 全 0 行（absmax 下限 1e-10） | 0 | 0 | 0 |
| ±65000 极值 | 0 | 0 | 0 |

### 5.2 服务内逐位检查

`VLLM_QWEN4_FUSED_MOE_ACTQUANT_CHECK=1`，真实 MoE 中间张量（startup dummy 与首个请求）：

```
FUSED-CHECK rows=65536 d=512 int8_maxdiff=0 scale_maxdiff=0   (3/3)
```

### 5.3 微基准（rows=59136, d=512，长 warmup 后）

| 路径 | 时间 |
|---|---:|
| `_C::silu_and_mul` | 0.273 ms |
| `per_token_quant_int8` | 0.128 ms |
| 两 op 背靠背（有干扰） | 0.402 ms |
| **融合（num_warps=1）** | **0.253 ms（1.59×）** |
| 融合（w2 / w4） | 0.272 / 0.314 ms |

### 5.4 端到端 greedy

同一 4K prompt、greedy 32 token：baseline 连跑 3 次逐字相同；融合臂（带 CHECK）也连跑
3 次逐字相同，且与 baseline 完全一致。更早一次融合臂出现的不同续写，经
`FUSED-CHECK`（0 diff）+ 复跑确认为台账已记录的 union/top-k run-to-run near-tie 噪声，
与本次改动无关。

## 6. 同场 200W A/B

两臂各重启一次，配置除 `ACTQUANT` 外完全相同；32K 先 warmup 再取热样本，256K 每次前
等 HBM ≤85°C（本次起始 63–73°C）。

32K（32 output）：

| arm | 样本（tok/s，括号为起始 HBM） | 热 median |
|---|---|---:|
| A 基线（ACTQUANT=0） | 6465 (65) / **7378.5 (65)** / **7370.8 (67)** | **7370.8** |
| B 融合（ACTQUANT=1） | 5785.9 (65，时钟爬升) / **7429.9 (66)** / **7425.5 (67)** | **7425.5** |

→ **+0.74%**（只比热样本；首轮慢是启动后时钟爬升，A 的 warmup/首轮同样慢）。

256K（16 output）：

| arm | 样本（tok/s） | median | TTFT |
|---|---|---:|---|
| A 基线 | 6938.1 / 6901.3 | **6919.7** | 37.34 / 37.54 s |
| B 融合 | 6976.6 / 6928.3 | **6952.5** | 37.14 / 37.40 s |

→ **+0.47%**。

> 附：第一次 B 尝试因为启动脚本里新加的导出行少了一个 `\` 续行，env 实际没进
> EngineCore（等价 baseline），得到 32K 7359.4 vs A 7370.8（−0.15%）——可作为
> 同场噪声量级参考。

## 7. 结论 / 回退

- **按目标指标 256K +0.47% < 1% → 未采纳**；32K +0.74% 也 <1%。
- 已回退：服务以 `ACTQUANT=0` 重启（代码保留、默认关）。回退只需
  `ACTQUANT=0 ./start-qwen4-160w.sh`，彻底还原用
  `*.bak.20261207-elemfuse`。
- 产物（均在 venv 里，env 默认关）：
  `patches/qwen4-elemfuse/qwen4-elementwise-fusion.diff`
  （int8_utils.py / fused_moe.py / triton_moe.py + 启动脚本）；
  `scripts/bench_qwen4_fused_silu_quant.py`（微基准）、
  `scripts/verify_qwen4_fused_silu_quant.py`（逐位验证）、
  `scripts/ab17_bench.py`（HBM 门控 A/B driver）。
- 备份：三个 venv 文件 + 启动脚本均 `*.bak.20261207-elemfuse`。

## 8. 剩余空间（给后续打包用）

本方向除 GDN 外的 elementwise 总量约 **450 ms = 6.8%**，但碎片化：

| 剩余候选 | 窗口占比 | 可回收 |
|---|---:|---:|
| `moe_sum_vec` 更快的归约 | 0.83% | ~0.1–0.15% |
| shared-expert `sigmoid*out` 合成 1 核 | 0.31% | ~0.15% |
| shared-expert `mul_silu_slice` | 0.22% | 已是融合核，≈0 |
| a1 quant（输入量化） | 0.33% | 需整行 absmax，无法并入 GEMM |
| `moe_align_block_size` + `topkGating` | 0.42% | MoE 基础设施，改动面大 |
| `_ple_conv` / compiled add / zeros / copy | 0.5% | 单项 ≤0.2% |

要把这个方向做到 ≥1%，需要 **同时打包 3–4 个** <0.2% 的改动（预计合计 ~0.8–1.0%），
单独立项都是噪声级。更大的桶（dense 28.5%、MoE GEMM 19.2%、union 18.8%）都在已判负
方向里。

## 9. 服务状态（实验结束）

- 生产：union+indexer + MoE tuned JSON（7392/676 BM64/BM32）+ TunableOp CSV，
  chunk 8192、1M、0.95；**200W 未改**（`Max Graphics Package Power 200.0`）。
- `ACTQUANT=0`（env 存在但为 0），`/health` **200**；
  `GPU KV cache size: 1,137,527`（≥1M）；1 APIServer + 1 EngineCore。
- 复测 32K 7259.5 tok/s（重启后首个请求，略低于热值，符合基线行为）。
- `dmesg | grep -ciE "amdgpu.*(fault|error)"` = **0**（实验前后一致）。
- GPU 锁已释放（`/tmp/qwen4-gpu.lock` 已删除）。

## 10. 复现

```bash
# profile（需 PROF=1 启动，--profiler-config 见 §1）
curl -X POST localhost:8000/start_profile -H 'Content-Type: application/json' \
  -d '{"delay_iterations":25,"max_iterations":6}'
/home/magicdian/vllm033/bin/python /home/magicdian/bench_qwen4_ctx.py 262144 n-prof 16
curl -X POST localhost:8000/stop_profile
python3 /tmp/analyze_torch_trace.py /tmp/vllm-prof17/dp0_*.trace.json.gz 60

# 算子验证 / 微基准
/home/magicdian/vllm033/bin/python scripts/verify_qwen4_fused_silu_quant.py
/home/magicdian/vllm033/bin/python scripts/bench_qwen4_fused_silu_quant.py

# A/B
ACTQUANT=0 ./start-qwen4-160w.sh          # arm A
ACTQUANT=1 ./start-qwen4-160w.sh          # arm B（+ CHECK=1 可做逐位检查）
python3 scripts/ab17_bench.py A 32k 3 ; python3 scripts/ab17_bench.py A 256k 2
```
