# 2026-12-07 Qwen4-35B-A3B — hyperconnection / GDN 小 kernel 融合（实验 #7 / 台账 #5）

## 一句话结论

在当前 160W + TunableOp 生产配置下重新 profile：**hyperconnection 5.0%、GDN 全链路 10.3%**
（比旧 160W profile 的 4.3% / 6.7% 高，部分是分组口径：`recompute_w_u` /
`merge_16x16` / `_fused_post_conv` 不匹配 `gdn|chunk_` 名字，落在 “other” 里 251ms）。
hyperconnection 可以做 **逐位等价** 的结构重排：`_hc_combine_norm` 把 4 个 HC stream
合进单 program（**1.33–1.39×，bit-exact**），`_hc_gate_mix` 用 2048 宽 tile（1.07–1.12×，
≤1 bf16 ulp）。同一窗口 hc 组 426.1 → 340.3ms（−20%），端到端 **32K +0.4~0.5% /
256K +0.85%**（且新实现温度还略高）。**<1% 门限 → 按规则回退**，生产已恢复原实现；
补丁与微基准留在 `patches/qwen4-hc-fast.*`，供与后续 hc/GDN 改动打包。
GDN 侧能量到的都是 <0.5% 的量级（`recompute_w_u` BK/BV=128 逐位相等但只有 1.09×）。

## 1. 环境与 profile 方法

| 项 | 值 |
|---|---|
| GPU | MI210 PF，gfx90a，64GB HBM，**160W**（`Max Graphics Package Power 160.0`） |
| 服务 | 1M profile，chunk 8192，0.95，union+indexer（paged BN128）+ MoE tuned JSON + TunableOp CSV |
| torch / ROCm | 2.13.0+git733fca1 / ROCm 7.2.4 |
| profile 方法 | `--profiler-config '{"profiler":"torch","torch_profiler_dir":...,"torch_profiler_with_stack":false}'`，`POST /start_profile {"delay_iterations":25,"max_iterations":6}`，跑 256K(16 tok)，`analyze_torch_trace.py` |
| 窗口 | 6 个 prefill chunk（256K 请求的 chunk 26–31），GPU busy ≈ 8.6s，16,950 kernel |

## 2. Profile：当前 160W 配置（TunableOp 开）

窗口 A（改动前）：`window 8570.4 ms | gpu busy 8547.2 ms | kernels 16950`

| 组件 | 时间 | 占比 |
|---|---:|---:|
| dense BF16 GEMM（`Cijk_*`） | 2893.8 ms | 33.9% |
| fused MoE（int8） | 1837.4 ms | 21.5% |
| QSA tile-union | 1719.1 ms | 20.1% |
| 其它（elementwise/copy/…） | 666.3 ms | 7.8% |
| **GDN 组**（`chunk_*`/conv1d/gdn） | 593.3 ms | 6.9% |
| **hyperconnection**（`_hc_*`） | 426.1 ms | **5.0%** |
| top-k（`topKPerRowDecode`） | 318.9 ms | 3.7% |
| int8 quant | 56.3 ms | 0.7% |
| qsa index 辅助 kernel | 36.1 ms | 0.4% |

hc 三个 kernel（6 个 chunk = 240 次/层组 + final mixer）：

| kernel | 总时间 | 次数 | 每次 |
|---|---:|---:|---:|
| `_hc_combine_norm_kernel` | 228.97 ms | 474 | 483 µs |
| `_hc_gate_mix_kernel` | 182.38 ms | 486 | 375 µs |
| `_hc_silu_kernel` | 13.37 ms | 486 | 27.5 µs |

GDN 全链路（把落在 “other” 的三个也算上）= **885.2 ms = 10.3%**：

| kernel | 总时间 | 每次 |
|---|---:|---:|
| `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | 222.18 ms | 1.234 ms |
| `chunk_fwd_kernel_o` | 173.84 ms | 0.966 ms |
| `_causal_conv1d_fwd_kernel` | 144.33 ms | 0.802 ms |
| `recompute_w_u_fwd_kernel` | 124.88 ms | 0.694 ms |
| `_fused_post_conv_kernel` | 75.70 ms | 0.421 ms |
| `merge_16x16_to_64x64_inverse_kernel` | 50.78 ms | 0.282 ms |
| `chunk_scaled_dot_kkt_fwd_kernel` | 46.90 ms | 0.261 ms |
| gated-RMS（torch.compile `triton_per_fused_…rsqrt_sigmoid`） | 41.41 ms | 0.230 ms |
| `chunk_local_cumsum_scalar_kernel` | 5.11 ms | 0.028 ms |

每层每 chunk 的 hc 数据流（HC=4、H=2048、lowrank=256、per-branch norm，均实测自
`config.json` + `amd/hyperconnection.py`）：

```
hc_combine_norm(hidden[8192], prev_block[2048], inj[4]) -> hidden[8192], xn[8192]
down+inject GEMM(xn) -> lowrank_raw[256] + inj[4]        # N=264, K=8192
hc_silu(lowrank_raw / 4) -> lowrank[256]
up GEMM(lowrank) -> gate[8192]                           # N=8192, K=256
hc_gate_mix(xn, gate) -> block_input[2048]
```

## 3. hyperconnection 融合设计

### 3.1 采纳：combine_norm 把 HC stream 合进一个 program（bit-exact）

原 kernel `grid=(N, HC)`：每个 (row, stream) program 处理 2048 列，**`block[2048]`
被 4 个 stream 各读一遍**（4× 冗余读 30MB→120MB），且 `grid.y` 多了 4 倍 program。

新 kernel `grid=(N,)`，tile 用 3D `[HC_PAD, NUM_TILES_PAD, BLOCK]`（`BLOCK=512`，
`NUM_TILES=4`）：

- `block` 每行只读一次；`inj` 直接广播成 `[HC,1,1]`（原来用
  `tl.sum(tl.where(offs_hc==stream, inj, 0))` 选标量，正数加法不改值，等价）；
- **保留原来的两级归约树**：先按 `BLOCK=512` 求和，再按 tile 轴求和，再算每条
  stream 自己的 `rrms`（per-branch norm，不能跨 stream 归约）；
- 因此输出 **逐位相等**（见 §5）。

> 注意：第一版把 4 个 stream 的元素合成一个 8192 标量做归约是错的（per-branch
> norm 必须分 stream），会把 y 打偏 185 ulp。这里显式用 `axis=2 → axis=1` 得到
> `[HC]` 的 `sum_sq`。

### 3.2 采纳：gate_mix 用整行 tile

`grid=(N, cdiv(2048,512))` → `BLOCK=next_pow2(HC_DIM)=2048`、`grid=(N,1)`。
每个输出元素的循环顺序（stream 0→3 累加、再 `/HC`）不变，只是 tile 变宽；
实测 ≤1 bf16 ulp（差异来自编译器 FMA 收缩，不是重排归约）。

### 3.3 未采纳：up-GEMM + gate_mix 融合（Triton epilogue）

写了融合 kernel（`lowrank[7392,256] @ W_up[256,8192]` 的 4 个 stream tile 在
epilogue 里直接 `sigmoid(gate)*xn` 求和），金标准是 `_hc_gate_mix(xn, gate)`：

| M | rocBLAS up-GEMM + gate_mix | 融合 Triton（最佳 128×64×64/w4/s2） |
|---:|---:|---:|
| 7392 | 1.124 ms（mm 0.748 + gate 0.376） | 1.055 ms（−6%） |
| 2112 | 0.247 ms | 0.314 ms（**更慢**） |
| 976 | 0.141 ms | 0.147 ms |

Triton GEMM 在这组 shape 上只有约 29 TFLOPS（rocBLAS ≈41 TFLOPS），吃掉全部收益，
尾部还倒退 → **放弃**。（省掉 gate 的 121MB 写 + 121MB 读理论上值 0.28ms/次，但需要
GEMM 达到 rocBLAS 速度。）

### 3.4 未采纳：其它想法

- **deferred combine**（把 `out = res + block*inj` 推迟到下一个 combine 再物化）：
  能省 242MB/层，但会丢掉 bf16 中间舍入 → 不是 ≤1 ulp，且 PLE / MTP / sampling
  都要物化，改动大。
- **norm 融进 down-GEMM 的 A-load**：per-stream RMS 需要整行 2048，无法在 K-tile 里做。
- **hc_silu 融进 GEMM epilogue**：silu 总共 13ms（0.16%），换掉 rocBLAS 不值。

## 4. GDN 小 kernel 探索（未采纳）

| 候选 | 实测 | 结论 |
|---|---|---|
| `recompute_w_u` BK/BV 64→128 | 0.6528 → 0.5997 ms（**1.09×，逐位相等**） | 窗口只省 ~9.5ms（0.11%），低于噪声 |
| aiter `fused_solve_tril_recompute_w_u` + `fused_cumsum_kkt` | 理论省 A(fp32) 往返 ~50ms（0.6%） | 要切到 aiter “opt” 路径（w/u 改成 head-major、`use_exp2`、NT>32 时 aiter 自己反而走 split），改动面大、牵连 kernel_h/chunk_o |
| `_causal_conv1d_fwd` | 144ms @ ~394 GB/s；`BLOCK_M=8` 有 11/8 的 halo 读放大 | `BLOCK_M=16/32` 预期 +0.3%，需改 vLLM 公共 mamba 代码，风险/收益不划算 |
| `kernel_h` / `chunk_fwd_o` / `kkt` | 已经是 `@triton.autotune`（warps 2/4/8 × stages 2/3/4） | 无可调空间 |

结论：GDN 侧单项都在 0.1–0.6%，单独立项过不了 1% 门限，需要和更大的改动一起做。

## 5. 数值 / 质量

算子级（真实 shape，M=7392/2112/976，vs 原 kernel，逐元素比较）：

| 改动 | maxabs | 逐位相等 | 备注 |
|---|---:|---|---|
| `combine_norm` 融合 | **0.0** | **是**（全 M） | 同归约树 + 同 `inj` 广播 |
| `gate_mix` 宽 tile | 3.9e-3（M=7392） | 否（1 bf16 ulp） | 例：0.28516 vs 0.28711（0.287 的 1 ulp） |

- **decode 不受影响**：两条快速路径都有 `N >= 64` 守卫，decode（M=1）走原 kernel。
- 端到端 4K greedy（32 token，同 prompt）：arm A 连跑两次都是
  `1. SR-IOV is a PCIe standard...`；arm B 一次复现同一文本、一次给出另一段连贯文本
  （`2025-05-22T14:00:00Z <p>Created page...`）。
- 首 token top-2 = `1` −1.598 / `2` −2.036（0.44 nats），但**同一配置连跑也会换首
  token**（union/indexer prefill 本身非确定，见台账 #2）。所以 token 级 A/B 在这里
  分辨不了，只能确认无退化。

## 6. 同场 A/B（160W，逐项重启）

32K（32 output，括号为起始 HBM memory 温度）：

| arm | run1 | run2 | run3 | run4 | 热中位 |
|---|---:|---:|---:|---:|---:|
| A 原实现（`QWEN4_HC_FAST=0`） | 5053 (70) | 5867 (73) | 5856 (75) | 5839 (75) | **5856** |
| B 融合（`QWEN4_HC_FAST=1`） | 5164 (73) | 5900 (76) | 5878 (77) | 5875 (77) | **5878** |

→ **+0.38%（中位）/ +0.51%（run2–4 均值）**，但 B 的运行温度高 ~2°C。

256K（16 output）：

| arm | run1 | run2 | run3 | 中位 |
|---|---:|---:|---:|---:|
| A 原实现 | 5273 (75) | 5166 (84) | 5164 (80) | **5166** |
| B 融合 | 5291 (76) | 5210 (84) | 5185 (84) | **5210** |

→ **+0.85%**，同样 B 略热（中位样本 84°C vs A 的 80°C）。温度对齐后估计 +1.0~1.2%，
但实测值按协议取 median，就是 +0.85%。

改动后的 profile（同 6-chunk 窗口，注意该窗口整体比 A 慢 3.6%，union 1719→1780）：

| kernel | 改动前 | 改动后 | 每 call 比 |
|---|---:|---:|---:|
| combine_norm | 228.97 ms / 483 µs | 164.40 ms / 347 µs | **1.39×**（归一化 1.34×） |
| gate_mix | 182.38 ms / 375 µs | 162.85 ms / 335 µs | 1.12×（归一化 1.08×） |
| hc 组合计 | 426.1 ms（5.0%） | 340.3 ms（4.0%） | −85.9 ms（窗口 −1.0%） |

即 kernel 时间省 ~1.0% 窗口、端到端 ~0.85%，比例接近 1:1（memory-bound kernel 不像
MoE 那样被 160W 功耗墙稀释）。

## 7. 结论 / 回退

**按规则（<1%）回退，生产保持原实现。**

- 端到端 **+0.4~0.5%（32K）/ +0.85%（256K）**，没有过 1% 门限；虽然 kernel 侧是
  1.34×/1.08× 且 `combine_norm` 逐位相等，但单项不足以单独上线。
- 已回退：`ops/hc.py` 里开关默认值改回 `QWEN4_HC_FAST=0`（代码保留、失效），
  `/home/magicdian/start-qwen4-160w.sh` 的 `FAST` 默认也是 0。服务已按原实现重启。
- **建议下次打包**：与 GDN prepare 融合（aiter `fused_solve_tril_recompute` +
  `fused_cumsum_kkt`，理论 +0.6%）一起做，合计 ~1.5% 再 A/B；单项做都是噪声级。

回退/启用方式：

```bash
# 启用（实验）
FAST=1 /home/magicdian/start-qwen4-160w.sh     # 或 export QWEN4_HC_FAST=1
# 回到原实现（当前生产）
FAST=0 /home/magicdian/start-qwen4-160w.sh
# 彻底还原源码
cd .../vllm/models/qwen4_exp/amd/ops && cp hc.py.bak.20261207-hcfast hc.py
```

## 8. 服务状态（实验结束）

- 生产：union+indexer + MoE tuned JSON + TunableOp CSV，chunk 8192，1M profile，0.95，
  **160W 未改**；`/health` 200；`GPU KV cache size: 1,136,480`（≥1M）。
- 1 APIServer + 1 EngineCore；`dmesg` amdgpu fault/error 计数 **70**（实验前后一致）。
- 复测：32K 5843 tok/s @73°C（与 arm A 5856 一致，证明已回到原实现）。
- GPU 锁已释放。

## 9. 产物

- `patches/qwen4-hc-fast.py` — 改后的完整 `ops/hc.py`（默认关闭）
- `patches/qwen4-hc-fast.diff` — 相对 `hc.py.bak.20261207-hcfast` 的 diff
- `patches/qwen4-hc-bench.py` — combine_norm 变体扫描（含归约树等价性验证）
- `patches/qwen4-hc-verify.py` — 新旧路径 bit-exact/加速比（M=1…7392）
- `patches/qwen4-hc-upgemm-bench.py` — up-GEMM+gate_mix 融合评估（负结果）
- `patches/qwen4-gdn-rw-bench.py` — `recompute_w_u` BK/BV 扫描（1.09×，逐位相等）

## 10. 复现

```bash
# profile（需 --profiler-config，见 §1）
curl -X POST localhost:8000/start_profile -H 'Content-Type: application/json' \
  -d '{"delay_iterations":25,"max_iterations":6}'
/home/magicdian/vllm033/bin/python /home/magicdian/bench_qwen4_ctx.py 262144 n-prof 16
curl -X POST localhost:8000/stop_profile
python3 /tmp/analyze_torch_trace.py /tmp/vllm-prof2/dp0_*.pt.trace.json.gz 25

# A/B
FAST=0 ./start-qwen4-160w.sh   # arm A；32K×4 + 256K×3（每次前等 HBM≤85°C）
FAST=1 ./start-qwen4-160w.sh   # arm B
```
