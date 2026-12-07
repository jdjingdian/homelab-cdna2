# 2026-12-07 Qwen4-35B-A3B — 剩余 “other” 小 kernel 打包（实验 #19，200W）

## 一句话结论

在 actquant + hc FAST 上线后的 200W profile 里，“other” 桶从 7.4% 降到 **6.7%（433.9 ms / 6.50 s
窗口）**；按 profile 选了三个**数值等价**的项打包（MoE 输出别名去掉一次 30 MB 回写拷贝、
bit-exact Triton `moe_sum`、bit-exact Triton SwiGLU），算子级全部 **0 diff**（服务内
`MOESUM-CHECK neq=0` 3/3），同场 200W A/B **256K 7,018.9 → 7,037.6 median（+0.27%）**、
**32K 7,519.7 → 7,515.5（−0.06%）**。按目标指标 256K **<1% → 未采纳、回退**（代码保留、
默认关）。“连续 <1%”计数 **0 → 1**。

同时确认了两条此方向的上限：`moe_sum` 已接近带宽、`silu+mul+quant` 融合核是**精确 SiLU
的算力瓶颈**（换 tile 无收益），GDN / shared-expert 的大块拷贝与 elementwise 卡在
compiled-graph 边界和 opaque custom op 上，无法在不改数值的前提下回收。

## 1. 环境与 profile

| 项 | 值 |
|---|---|
| GPU | MI210 PF，gfx90a，64GB HBM，**200W**（`power1_cap=200000000`，全程未改） |
| 服务 | 1M profile，chunk 8192，0.95；union Triton build + indexer BN128 + MoE 7392 BM64 / 676 BM32 + TunableOp CSV；`FAST=1 ACTQUANT=1` |
| torch / ROCm | 2.13.0+git733fca1 / ROCm 7.2.4 |
| profile | `/tmp/start-prof19.sh`（生产启动脚本副本）`PROF=1` + `torch_profiler_record_shapes=true`，`/start_profile {"delay_iterations":25,"max_iterations":6}`，跑 256K（16 tok），`stop_profile` |
| 窗口 | 6 个 256K 尾段 chunk，GPU busy **6,497.6 ms**，**13,668** kernel（profile 下 TTFT 54.2 s，只看占比） |

### 1.1 组件占比（analyzer 分组）

| 组件 | ms | 占比 |
|---|---:|---:|
| dense + 其它 GEMM（`Cijk_*` / `aten::mm`） | 2,402.8 | 37.0% |
| MoE（`fused_moe_kernel` + `moe_*`） | 1,282.1 | 19.7% |
| QSA tile-union | 1,220.2 | 18.8% |
| GDN（chunk/conv/recompute/post/merge/kkt） | 505.5 | 7.8% |
| **other（本实验目标）** | **433.9** | **6.7%** |
| hyperconnection | 305.0 | 4.7% |
| indexer top-k | 245.5 | 3.8% |
| int8 quant（a1） | 73.1 | 1.1% |
| indexer 辅助 | 29.4 | 0.5% |

> 与 #17 的 pre-actquant profile 相比：`act_and_mul`（53.5）与一半的 `_per_token_quant_int8`
> 被 #17/#18 的融合核（`_silu_and_mul_per_token_quant_int8`，57.7 ms）替代，“other” 485.6 → 433.9 ms。

### 1.2 “other” top（kernel 时间，已排除 dense / MoE GEMM / union / GDN 计算 / hc / indexer / top-k）

| # | kernel / 事件 | ms | 调用 | 平均 | 归属 / 判断 |
|---:|---|---:|---:|---:|---|
| 1 | `triton_per_fused__to_copy_add_mean_mul_pow_rsqrt_sigmoid` | 34.6 | 180 | 0.192 | GDN gated-RMS（已判负，不碰） |
| 2 | `aten::mul`（`[7392,1]×[7392,2048]`） | 17.9 | 240 | 0.074 | shared-expert `sigmoid(gate)*out` |
| 3 | `__amd_rocclr_copyBuffer`（`[7392,32,128]`） | **16.9** | 180 | 0.094 | GDN core 图边界物化拷贝（见 §4.3） |
| 4 | `triton_poi_fused_add_1`（`[7392,2048]×2`） | 16.6 | 234 | 0.071 | shared + routed 相加 |
| 5 | `triton_poi_fused_mul_silu_slice_0` | 14.7 | 240 | 0.061 | shared-expert SwiGLU（inductor） |
| 6 | `_ple_conv_kernel`（`[7392,8192]`×3） | 13.2 | 6 | **2.20** | PLE 短卷积（≈275 GB/s，未来可做） |
| 7 | `Cijk_*MT4x32x64` | 12.2 | 240 | 0.051 | shared-expert gate GEMV（N=1，≈600 GB/s） |
| 8 | `__amd_rocclr_copyBuffer`（`[7392,2048]`） | **12.1** | 246 | 0.049 | **MoE 输出回写拷贝（本实验已去除）** |
| 9 | `_expand_qsa_indices_kernel` | 12.1 | 700 | 0.017 | indexer 辅助 |
| 10 | `_build_union_kernel` | 12.0 | 60 | 0.200 | union build（#8 已优化） |
| 11 | `triton_poi_fused_mul_sigmoid_view_0` | 11.3 | 60 | 0.189 | QSA 层输出门控 |
| 12 | `triton_poi_fused_zeros_2`（`[7392,32,128]`） | 9.7 | 168 | 0.058 | GDN 图内清零 |
| 13 | `_hc_silu_kernel` | 9.4 | 486 | 0.019 | hc（#7 已判负） |
| 14 | `aten::fill_`（含 60×60.5 MB `[7392,16,256]`） | 9.1 | 438 | 0.021 | QSA / 清零 |
| 15 | `_moe_C::moe_align_block_size` + `count_and_sort` | 18.4 | 480 | — | C++（`_moe_C`），无 Python 旋钮 |
| 16 | `topkGating<8,256,...>` | 13.5 | 240 | 0.056 | C++（`_moe_C`） |
| 17 | `moe_sum_vec_kernel` | 54.7 | 240 | 0.228 | MoE 归约（1.32 TB/s，接近带宽） |
| 18 | `_silu_and_mul_per_token_quant_int8` | 57.7 | 240 | 0.240 | #17 融合核（**算力瓶颈**，§4.1） |

长尾（`aten::index/index_put` ~12 ms、`floor_divide` 4.7、`ple_gate` 3.7、`direct_copy`、
`masked_fill` 等）合计约 190 ms，单项均 ≤0.2% 窗口。

## 2. 实现的三项（全部数值等价）

### A. MoE 输出别名（去掉一次 `[M, hidden]` 回写拷贝）

vLLM 上游在 `FusedMoEKernelModularImpl._fused_experts` 里已有 output-alias 优化，但 ROCm
分支**只对 AITER fused MoE 打开**（`rocm_aiter_ops.is_fused_moe_enabled()`），我们是
`VLLM_ROCM_USE_AITER=0` 的 Triton 路径，所以每次 MoE 都多一次
`workspace → output` 的 30.3 MB `copyBuffer`（246 次 = 12.1 ms/窗口）。源码注释就称这是
“Copy 2 of the double-copy MoE write-back path”。

`TritonExperts.apply(output=...)` 本身就把 `moe_sum` 写进传入的 `output`，因此把别名条件
扩到 `TritonExperts`（`type(self.fused_experts).__name__` 白名单）是安全的：
`_fused_experts` 返回的 `fused_out` 就是 `output`，下游
`TopKWeightAndReduceNoOP.apply` 命中 `output is fused_expert_output` 直接跳过拷贝。
env：`VLLM_QWEN4_MOE_OUT_ALIAS`（默认 0）。数值：同一 `moe_sum` kernel、同一份字节，只是
目标指针不同 → 逐位等价。

### B. bit-exact Triton `moe_sum`

`moe_sum_vec_kernel` 读 `[7392,8,2048]` bf16（242 MB）写 30.3 MB，0.228 ms = **1.32 TB/s**
（HBM 峰值约 1.6）。写一个 Triton 版（fp32 按 k 升序累加、最后一次舍入到 bf16，一 program
一行、`BLOCK_N=2048`、`num_warps=8`）：

| 用例 | 结果 |
|---|---|
| M ∈ {7392, 8192, 2112, 980, 3, 1} × 幅值 {0.01, 1, 30}、全 0、±65000 | **maxerr 0 / 0 个不同元素**（逐位） |
| 速度（M=7392, top_k=8, H=2048） | C++ 235.8–237.7 µs → **Triton 218.9–220.2 µs（1.07–1.09×）** |

服务内自检（`VLLM_QWEN4_TAIL_CHECK=1`）：`MOESUM-CHECK rows=8192 hidden=2048 top_k=8 neq=0` 3/3。
env：`VLLM_QWEN4_TRITON_MOE_SUM`（默认 0），两处 call site（modular `TritonExperts.moe_sum`、
legacy `fused_experts_impl`）。

### C. bit-exact Triton SwiGLU（shared expert）

inductor 的 `mul_silu_slice` 对 shared-expert `SiluAndMul` 做的是**单次舍入**
`bf16(silu_f32(x1) * x2)`（已验证：与 `(silu(float(x1))*x2).to(bf16)` 只差 7/3.78M 个元素）。
自己写 Triton 版时：

- 用 `x1/(1+tl.exp(-x1))` → 与 inductor 差 **1 ulp**（幅值 ≥3 时约 1e-4 比例的元素）；
  因为 `tl.exp` 与 libdevice `__nv_expf` 末位不同，而单次舍入把 fp32 差异暴露出来。
- 换成 `libdevice.exp` 后 → **0 diff**（M ∈ {7392, 8192, 2112} × 幅值 {0.1, 1, 3, 30, 300} 全部 neq=0）。
- 速度（7392×1024 → 7392×512）：inductor 62.2 µs → **Triton 35.4 µs（BM4/BN256/w4，1.76×）**；
  tile 扫描 35.4–38 µs 一片平台，`neq` 全 0。

作为对照：`_C.silu_and_mul` 只要 **26.8 µs**，但它是“先 round 到 bf16 再乘”，与 inductor 的
单次舍入在 26% 元素上差 1 ulp（**没有**采用）。env：`VLLM_QWEN4_SE_ACT_CUSTOM`（默认 0），
在 `Qwen2MoeMLP`（Qwen3Next 的 shared expert）里走自定义 op。

## 3. 同场 200W A/B

两臂各重启一次，配置只差这三个 env（都跑同一份打过补丁的代码，排除代码差异）。
32K 先 warmup 再取热样本；256K 每次前等 HBM ≤85 °C（A 起始 63/72 °C，B 65/72 °C）。

32K（32 output）：

| arm | 热样本 tok/s | median | TTFT |
|---|---|---:|---:|
| A（三个 env=0） | 7520.0 / 7519.7 / 7505.7 | **7519.7** | 4.34 s |
| B（三个 env=1） | 7522.2 / 7515.5 / 7502.1 | **7515.5** | 4.35 s |

→ **−0.06%**（两臂极差都 <0.25%，落在噪声里）。

256K（16 output）：

| arm | 样本 tok/s | median | TTFT |
|---|---|---:|---:|
| A | 7037.3 / 7000.4 | **7018.9** | 36.82 / 37.01 s |
| B | 7057.4 / 7017.9 | **7037.6** | 36.71 / 36.92 s |

→ **+0.27%**（目标指标 <1%）。

**账目对账**：三项 kernel 侧理论节省 = 12.1（拷贝）+ 4.5（moe_sum）+ 6.0（SwiGLU）
≈ **22.6 ms / 6498 ms = 0.35%**；实测 256K +0.27%、32K −0.06%。差额来自新增的 Python
dispatch（Triton kernel 与 custom op 各多一次 launch，240 次/请求）和 run-to-run 噪声。

参考：未打补丁的生产在同一小时早段测得 32K 7492.6 / 256K 7025.6（与 A 一致，±0.36%/−0.1%）。

## 4. 为什么这个方向到不了 1%（本实验确认的负结果）

### 4.1 `silu+mul+int8 quant` 融合核是算力瓶颈，不是带宽

隔离实验（59136×1024，均为同一访存模式）：

| 变体 | 时间 | 有效带宽 |
|---|---:|---:|
| 只读两路（silu 的两半） | 89.8 µs | 1,349 GB/s |
| 单路拷贝 → int8 | 77.5 µs | 1,172 GB/s |
| **silu + absmax + scale，输出 bf16** | **230.5 µs** | 788 GB/s |
| 同上 + int8 截断 | 214.2 µs | 707 GB/s |
| 生产核（含 `round_int8`） | 235.8 µs | 642 GB/s |

即：读只要 90 µs，**精确 SiLU（`exp` + 正确舍入的除法）本身约 140 µs**。tile 扫描
（BM 1/2/4/8 × BN 512/1024/2048 × warps 1/2/4/8，全部 bit-exact）落在 228–237 µs 平台，
没有可回收空间。要更快只能改成 bf16 先舍入（`_C.silu_and_mul` 的语义），那会改变数值。
`per_token_quant_int8`（a1）同理：74 µs / 614 GB/s，上限约 20 µs，约 0.07% E2E。

### 4.2 `moe_sum` 已接近带宽

242 MB 读 + 30 MB 写在 1.32 TB/s；理论下限 ≈45 ms（0.7%），Triton 版只再快 1.07×。

### 4.3 两个大拷贝卡在图边界 / custom op

- `copyBuffer [7392,32,128]`（60.5 MB × 180 = 16.9 ms）：位于 GDN 层 compiled graph 的出口，
  紧接 `ssm_state` 视图（`as_strided [1087,32,128,128]`）与下一个 graph 的 gated-RMS；
  是 Inductor 为“graph 输出不得别名输入”做的物化拷贝，改它要动编译边界，风险 > 收益。
- `aten::mul`（17.9 ms，`sigmoid(gate)*out`）与 `triton_poi_fused_add_1`（16.6 ms，
  `shared + routed`）被 opaque 的 `moe_forward_shared` custom op 隔开，Inductor 无法融合；
  要融合得改 custom op 的返回签名，并把目前**重叠在 aux stream** 的 shared expert 串行化，
  净值很可能为负，未做。

### 4.4 C++ 侧没有旋钮

`moe_align_block_size` + `count_and_sort_expert_tokens`（18.4 ms）与 `topkGating<8,256,...>`
（13.5 ms）都在预编译的 `_moe_C` 里，Python 侧只能换实现（重编译）而不是调参。

### 4.5 剩余的确定候选（下次可打包）

| 候选 | 窗口占比 | 备注 |
|---|---:|---|
| `_ple_conv`（13.2 ms，6 次，≈275 GB/s） | 0.20% | 每 chunk 一次，`[7392,8192]`×3，访存效率明显偏低 |
| shared-expert gate GEMV（12.2 ms，≈600 GB/s） | 0.19% | 换 Triton GEMV 可 ~2×，但 fp32 归约顺序不同 → ≤1–2 ulp |
| `zeros_2`（9.7 ms） | 0.15% | 需确认 GDN 是否全量写入 |
| a1 quant（74 µs/次 vs 理论上限 40 µs） | 0.07% | 同 §4.1 |

即使全拿下也只有 ~0.6%；这个方向已经被切碎到单项 <0.25% 的量级。

## 5. 结论 / 回退

- **按目标指标 256K +0.27% < 1% → 未采纳**，32K −0.06% 同样 <1%。启动脚本三个默认值
  已改回 **0**；服务以生产配置重启。代码保留（env 门控，默认关）。
- “连续 <1%”计数 **0 → 1**。
- 回退开关：
  ```bash
  MOE_OUT_ALIAS=0 TRITON_MOE_SUM=0 SE_ACT_CUSTOM=0 ./start-qwen4-160w.sh   # 默认值
  MOE_OUT_ALIAS=1 TRITON_MOE_SUM=1 SE_ACT_CUSTOM=1 ./start-qwen4-160w.sh   # 复测打包臂
  ```
  彻底还原源码：`*.bak.20261207-other19`（modular_kernel / triton_moe / fused_moe /
  qwen2_moe / start script），并删除新增的
  `vllm/model_executor/layers/qwen4_moe_tail.py`。

## 6. 产物

- `patches/qwen4-otherkernels/qwen4_moe_tail.py`（新模块：Triton `moe_sum` +
  `silu_and_mul_f32` custom op + 一次性 log/自检）
- `patches/qwen4-otherkernels/qwen4-moe-out-alias.diff`（modular_kernel）
- `patches/qwen4-otherkernels/qwen4-triton-moe-sum.diff`（TritonExperts.moe_sum）
- `patches/qwen4-otherkernels/qwen4-legacy-moe-sum.diff`（legacy fused_experts_impl）
- `patches/qwen4-otherkernels/qwen4-se-act.diff`（Qwen2MoeMLP）
- `patches/qwen4-otherkernels/qwen4-start19.diff`（启动脚本三个 env + SLU）
- 脚本：`/home/magicdian/bench_moe_sum_triton.py`（bit-exact + tile 扫描）、
  `bench_actquant_iso.py`（actquant 瓶颈隔离）、`bench_actquant_tune.py`、
  `bench_se_act.py`（SwiGLU 变体）、`/tmp/sweep_se.py`（SwiGLU tile 扫描）、
  `/tmp/apply19.py`（补丁器）、`/tmp/patch_logs19.py`

## 7. 复现

```bash
# profile（生产脚本副本 + record_shapes）
sed 's#/tmp/vllm-prof17#/tmp/vllm-prof19#; s#"torch_profiler_with_stack":false#"torch_profiler_with_stack":false,"torch_profiler_record_shapes":true#' \
  /home/magicdian/start-qwen4-160w.sh > /tmp/start-prof19.sh
PROF=1 LOGF=/tmp/qwen4-prof19.log bash /tmp/start-prof19.sh
curl -X POST localhost:8000/start_profile -H 'Content-Type: application/json' \
  -d '{"delay_iterations":25,"max_iterations":6}'
/home/magicdian/vllm033/bin/python /home/magicdian/bench_qwen4_ctx.py 262144 n-prof19 16
curl -X POST localhost:8000/stop_profile
python3 /tmp/analyze_torch_trace.py /tmp/vllm-prof19/dp0_*.trace.json.gz 20

# 算子验证 / 微基准
/home/magicdian/vllm033/bin/python /tmp/test_tail2.py      # silu_and_mul_f32 vs inductor
/home/magicdian/vllm033/bin/python bench_moe_sum_triton.py # moe_sum bit-exact + speed
/home/magicdian/vllm033/bin/python bench_actquant_iso.py   # actquant 瓶颈隔离

# A/B
MOE_OUT_ALIAS=0 TRITON_MOE_SUM=0 SE_ACT_CUSTOM=0 ./start-qwen4-160w.sh   # arm A
MOE_OUT_ALIAS=1 TRITON_MOE_SUM=1 SE_ACT_CUSTOM=1 ./start-qwen4-160w.sh   # arm B
python3 ab17_bench.py A19p 32k 3 ; python3 ab17_bench.py A19p 256k 2
# 生效检查（runtime log，不是 /proc）
grep -E "MoE output alias|triton moe_sum|fused silu_and_mul_f32|MOESUM-CHECK" /tmp/qwen4-ab19-B.log
```

## 8. 服务状态（实验结束）

- 生产配置恢复：union build + indexer BN128 + MoE tuned（7392 BM64 / 676 BM32）+
  TunableOp CSV + `FAST=1 ACTQUANT=1` + `MOE_OUT_ALIAS=0 TRITON_MOE_SUM=0
  SE_ACT_CUSTOM=0`；chunk 8192、1M、0.95；1 APIServer + 1 EngineCore。
- `GPU KV cache size: 1,137,527`（≥1M）；`/health` **200**。
- runtime log 只有两条既有 fast path（`Qwen4 HC fast path active`、
  `Qwen4 fused silu_and_mul+int8-quant active`），**没有**本实验三条 active log。
- 恢复后 32K 三次 7,488.4 / 7,482.5 / 7,461.2（median **7,482.5**），与 A 臂一致。
- **200W 未改**（`power1_cap = 200000000`）；HBM 60 °C；
  `dmesg | grep -ciE "amdgpu.*(fault|error)"` = **84**（实验开始前后一致）。
- GPU 锁已释放（`/tmp/qwen4-gpu.lock` 已 rmdir）。
