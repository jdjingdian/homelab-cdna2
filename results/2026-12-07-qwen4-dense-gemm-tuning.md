# 2026-12-07 Qwen4-35B-A3B — dense BF16 GEMM 调优（TunableOp / hipBLASLt，实验 #5 / 台账 #4）

## 一句话结论

这个 torch/ROCm 构建**默认就走 hipBLASLt**（`preferred_blas_library()=Cublaslt`），
所以 `TORCH_BLAS_PREFER_HIPBLASLT=1` 是空操作；**强制纯 rocBLAS 反而慢 ~1.5%**。
真正有效的是 **PyTorch TunableOp 逐 shape 选库**：用预生成的 tuned CSV（`TUNING=0`）
后，160W 同场温度对齐 **32K +4.0%（中位，+2.7~+5.1%）**、**256K 稳态 +5.1%**，
数值等价（bf16 1 ulp；4K greedy 逐字相同）。**保留并已上线**。首次在线调优要
**813s**（新 prompt 长度再补 ~2min），因此生产必须用 `TUNING=0` + 预生成 CSV。

## 环境

| 项 | 值 |
|---|---|
| GPU | MI210 PF，gfx90a，64GB HBM，**160W**（Max Graphics Package Power 160.0） |
| 服务 | 1M profile，chunk 8192，0.95，union+indexer（paged BN128，pack off）+ MoE tuned JSON |
| torch | 2.13.0+git733fca1，HIP 7.2.53211，ROCm `/opt/rocm-7.2.4` |
| hipBLASLt | `libhipblaslt.so.1`（100202-dabb6df2b9），torch 已链接 |
| 时间 | 2026-12-06 23:30 – 2026-12-07 00:56 UTC，全部串行，GPU 锁持有 |

## 1. 能力检查

小 matmul（M=7392，K/N 取模型常见值）分别跑三种配置，输出对 fp32 参考比较：

| 配置 | preferred backend | 结果 | 输出 |
|---|---|---|---|
| baseline（不设 env） | `Cublaslt`（heuristic） | 正常 | — |
| `TORCH_BLAS_PREFER_HIPBLASLT=1` | `Cublaslt` | 正常，**与 baseline 完全同 kernel、同耗时** | maxerr ≈ 1 bf16 ulp |
| `TORCH_BLAS_PREFER_HIPBLASLT=0` | `Cublas`（rocBLAS） | 正常 | maxerr ≈ 1 bf16 ulp |
| `PYTORCH_TUNABLEOP_ENABLED=1` | TunableOp | 正常，写出 tuned CSV | maxerr ≈ 1 bf16 ulp |

要点：

- **`TORCH_BLAS_PREFER_HIPBLASLT=1` 无意义**：torch 2.13 在 gfx90a 上默认就解析为
  hipBLASLt（`Cublaslt`）。生产 profile 里的 25.3% `Cijk_*` 就是 hipBLASLt 的
  Tensile kernel。
- **TunableOp 环境变量名是 `PYTORCH_TUNABLEOP_FILENAME`**（不是 `..._FILE`；
  本 torch 版本里 `_FILE` 被忽略，会写到默认 `tunableop_results0.csv`）。
- TunableOp 同时可调 rocBLAS 与 hipBLASLt，输出 CSV 带版本校验
  （PT / HIP / HIPBLASLT / ROCBLAS / GCN_ARCH）。
- 正确性：GEMM 输出对 fp32 参考 maxabs 0.500 / meanabs 0.0509（参考值 absmax 219.6），
  即 **1 个 bf16 ulp**，属于算法切换的正常舍入差。

## 2. Shape profile（aten::mm）

复用 `/tmp/vllm-prof/...pt.trace.json.gz`（启动参数 `torch_profiler_record_shapes=true`，
32K 请求窗口，约 6 个 prefill iteration）。按 External id 关联 kernel，top shapes：

| (M,N,K) | kernel ms | 次数/窗口 | 推断用途 |
|---|---:|---:|---|
| 7392, 12288, 2048 | 447.0 | 120（30 GDN 层 ×4 chunk） | GDN in-proj（q,k,v,gate） |
| 7392, 2048, 4096 | 208.7 | 160（40 层 ×4） | attention O-proj |
| 7392, 8192, 256 | 187.8 | 324 | hyperconnection up-proj（K=256） |
| 7392, 272, 8192 | 122.5 | 320 | GDN out / scale-alpha |
| 7392, 9216, 2048 | 118.6 | 40（10 full-attn ×4） | full-attn QKV(+gate) |
| 7392, 1024, 2048 | 51.9 | 160 | hyperconnection down-proj |
| 7392, 2048, 512 | 35.4 | 160 | shared-expert out |
| 7392, 2048, 1 | 24.0 | 160 | norm/scale |
| 7392, 256, 2048 | 20.8 | 160 | MoE gate |
| 7392, 640, 2048 | 11.7 | 40 | full-attn 小投影 |
| 7392, 2048, 64 | 8.3 | 120 | GDN gate |
| 合计（匹配到 kernel） | 1399.8 | | |

- 生产满 chunk 的 M 实测仍是 **7392**（和 MoE 一致），tail M = **2112 / 976–977**；
  另有 startup dummy 的 M=8192/16。
- shape 时间只用于排序（profiler 低占空比会放大/缩小单项），绝对值不代表 E2E。
- 用途列是按 N/K 推断的，未逐层加钩子确认。

## 3. 微基准：hipBLASLt vs rocBLAS（NN 布局，160W，30-iter median）

| (M,N,K) | hipBLASLt ms | rocBLAS ms | 更快 |
|---|---:|---:|---|
| 7392,12288,2048 | 6.943 | 6.920 | 平 |
| 7392,2048,4096 | 2.279 | 2.219 | rocBLAS +2.7% |
| 7392,8192,256 | 0.955 | **0.682** | **rocBLAS +40%** |
| 7392,272,8192 | **0.687** | 1.096 | **hipBLASLt +60%** |
| 7392,9216,2048 | 5.208 | 5.214 | 平 |
| 7392,1024,2048 | 0.637 | 0.645 | 平 |
| 7392,2048,512 | 0.371 | 0.361 | rocBLAS +3% |
| 7392,256,2048 | 0.222 | 0.221 | 平 |
| 7392,640,2048 | **0.360** | 0.389 | hipBLASLt +8% |
| 7392,64,2048 | 0.102 | 0.095 | rocBLAS +8% |
| 7392,256,8192 | **0.488** | 0.583 | hipBLASLt +19% |
| 7392,1,2048 | 0.188 | 0.111 | rocBLAS +69% |
| 2112,12288,2048 | **1.844** | 2.121 | hipBLASLt +15% |
| 974,12288,2048 | **0.952** | 1.035 | hipBLASLt +9% |

说明：微基准用 NN 连续布局，生产是 TN（`weight.t()`），排序不完全等价；
TunableOp 自己在真实调用上逐 shape 调优，结果见下。但结论一致：
**没有单一库全赢**，逐 shape 选择才有收益。

### TunableOp 的选择（生产 TN 布局，CSV 统计）

66 条 GEMM 记录：**48 rocBLAS / 7 hipBLASLt / 11 Default(=hipBLASLt)**。
M=7392 的主要 shape：12288、9216、8192×256、256、512、64、1、10240 → rocBLAS；
2048×4096(O)、1024、640 → hipBLASLt；272×8192 → Default。
覆盖 M = 8192（dummy）、7392、2112、976、977、16，即 32K 生产路径全部命中。

## 4. 同场 A/B（160W，逐项重启，32K 热 + 256K）

括号为**起始 HBM memory 温度**。所有 32K 为 32 output token；256K 为 16 output token。

### 32K 热（prefill tok/s）

| arm | run1 | run2 | run3 | run4 | run5 | run6 |
|---|---:|---:|---:|---:|---:|---:|
| baseline A1 | 5580 (77) | 5519 (80) | 5410 (83) | 5345 (85) | 5273 (87) | 5238 (87) |
| baseline A2 | 5526 (81) | 5461 (82) | 5392 (84) | 5338 (85) | 5297 (86) | 5272 (87) |
| rocBLAS (`PREF_HIPBLASLT=0`) | 5596 (72) | 5556 (76) | 5498 (78) | 5415 (81) | 5317 (84) | 5247 (85) |
| TunableOp 在线调优冲掉后 | 5530 (88) | 5590 (86) | 5637 (85) | 5662 (84) | 5673 (84) | 5742 (80) |
| **TunableOp 缓存 CSV（TUNING=0）** | **5673 (81)** | **5616 (84)** | **5583 (84)** | **5561 (86)** | **5568 (86)** | **5560 (85)** |

温度对齐（baseline 用 A1/A2 同温度插值）：

| 起始 HBM | baseline | rocBLAS | TunableOp cached | 增益 |
|---:|---:|---:|---:|---:|
| 81°C | 5526 | 5415 | 5673 | **+2.7%** |
| 84°C | 5392 | 5317 | 5583–5616 | **+3.5~4.2%** |
| 85°C | 5338–5345 | 5247 | 5560 | **+4.2%** |
| 86°C | 5297 | — | 5561–5568 | **+5.1%** |

→ **32K 中位 +4.0%**（两套 baseline 互差 <1%，可复现）；rocBLAS 为 **−1.5%**。
TunableOp 每 run 升温也更慢（6 次 81→85°C，baseline 78→87°C）。

### 256K（prefill tok/s）

| arm | run1 | run2 | run3 | 稳态取值 |
|---|---:|---:|---:|---:|
| baseline A1 | 3851 (85) | 4460 (85) | **4840 (82)** | 4840 |
| baseline A2 | 3893 (84) | 4555 (85) | **4835 (83)** | 4835 |
| rocBLAS | 3979 (85) | 4687 (84) | 4745 (82) | 4745 |
| **TunableOp cached** | **5026 (84)** | **5121 (81)** | **5084 (85)** | **5084** |

- baseline 前两次是冷却/低时钟惩罚（按台账取稳态 run）；rocBLAS **−2.0%**；
  **TunableOp +5.1%**（5084 vs 4835–4840）。
- TunableOp 三个 256K 全部落在 5.0–5.1K，没有出现 baseline 的 3.9K 冷启动坑。

## 5. 质量

| arm | 4K greedy（32 token） | 首 token top-2 logprob |
|---|---|---|
| baseline A1 | ` # SR-IOV\n\n## Overview...` | — |
| baseline A2 | `SR-IOV is a PCIe standard...` | `SR` −1.690 / `#` −2.440 |
| rocBLAS | `SR-IOV is a PCIe standard...` | — |
| **TunableOp** | `SR-IOV is a PCIe standard...` | `SR` −2.124 / `#` −2.436 |

- **4K greedy 与 baseline A2 逐字相同**；32K greedy TunableOp =
  `# SR-IOV\n\n## Overview...`，与 baseline A1 的 32K 输出逐字相同。
- 同一 baseline 配置连跑两次（A1 vs A2）自己就从 ` # SR-IOV` 变成 `SR-IOV`，
  证实是 top-k/归约的 near-tie 噪声，不是本改动引入。
- 输出连贯，无乱码/重复；top-2 仍是 `SR`/`#`，间隔 0.31–0.75 nats。
- GEMM 级数值等价（1 bf16 ulp），未改任何选择/路由逻辑。

## 6. 部署配置（已生效）

启动命令在原有基础上**只加 3 个 env**：

```bash
export PYTORCH_TUNABLEOP_ENABLED=1
export PYTORCH_TUNABLEOP_TUNING=0          # 生产必须 0
export PYTORCH_TUNABLEOP_FILENAME=/home/magicdian/tunableop_rocm.csv
```

- TunableOp 自动加 device ordinal：实际读取
  **`/home/magicdian/tunableop_rocm0.csv`**（71 行：5 validator + 66 GEMM）。
- 仓库副本：`homelab-cdna2/scripts/tunableop-MI210-gfx90a-rocm7.2.4.csv`。
- 回滚：去掉上述 3 个 env 即可回到 baseline（hipBLASLt），无其它改动。
- `TORCH_BLAS_PREFER_HIPBLASLT` **不要设**（默认就是 hipBLASLt；设 0 会掉 1.5%）。

### 调优成本（为什么必须 TUNING=0）

| 场景 | 代价 |
|---|---:|
| 首次启动 + 第一个 32K 请求（`TUNING=1`，全 shape 调优） | **813 s**（13.5 min）|
| 换一个 prompt 长度（新的 tail M，再补调） | **~128 s** |
| `TUNING=0` + 已覆盖 shape 的首次请求 | **6.58 s TTFT**（正常）|
| `TUNING=0` + 未覆盖 shape | 走 `Default`（=hipBLASLt baseline），不调优、不卡顿 |

## 7. 服务状态

- 当前运行：TunableOp `TUNING=0` + 缓存 CSV，union+indexer+MoE tuned JSON，
  chunk 8192，0.95，**160W**；`/health` 200。
- `GPU KV cache size: 1,137,527`（比 baseline 1,139,620 少 0.18%，仍 ≥1M）。
- 1 个 APIServer + 1 个 EngineCore；`dmesg` amdgpu fault/error 计数 **0**（实验前后一致）。
- GPU 锁 `/tmp/qwen4-gpu.lock` 已释放。

## 8. 结论 / 风险 / 下一步

**保留并上线 TunableOp（TUNING=0 + 预生成 CSV）**：32K 中位 **+4.0%**、256K 稳态
**+5.1%**，远超 1% 门限。强制单一 rocBLAS 是负收益（−1.5%），hipBLASLt 已是默认。

风险：

1. **CSV 有版本锁**（PT 2.13.0 / HIP 702 / hipBLASLt 100202 / rocBLAS 5.2.0 /
   gfx90a）。升级 torch 或 ROCm 后 TunableOp 会拒绝旧文件 → 回落到 Default
   （=baseline 性能），但升级后必须重跑一次调优并更新 CSV。
2. **绝不要在生产开 `TUNING=1`**：首请求 813s，换 prompt 长度 +2min，属于不可接受
   的延迟尖峰。缺 shape 时让 `Default` 兜底。
3. 未覆盖的 tail shape 使用 Default（hipBLASLt），即 baseline 行为，不会回归。
4. TunableOp 每次调用多一层查表，收益已覆盖开销；但若未来某个 shape 变慢，可把
   CSV 中该行第 3 列改成 `Default` 单点回退。
5. 调优是在 160W、热时钟下做的；若改回 200W，建议重跑一次微基准/调优（排名可能微调）。
6. KV 少 0.18%，对 1M 窗口无影响。

下一步建议（本轮未做）：

- **QKV+RoPE / MLP 激活融合**：dense GEMM 的剩余时间主要是 7392×12288×2048（GDN in）
  和 7392×2048×4096（O）这类大 mm，融合 RoPE/激活能省 elementwise 与一次读写，
  但需要改模型代码，作为独立实验。
- 用 `TUNING=1` 在**离线**跑一批常见 prompt 长度，把 256K tail 的 shape 也补进 CSV
  （预计 <0.2% 收益，优先级低）。
- 若切 200W，重跑 `scripts/tunableop-*` 的调优（半天内可完成）。

## 9. 复现

```bash
# 能力检查（服务可运行；小 matmul 不影响）
export LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib64
TORCH_BLAS_PREFER_HIPBLASLT=1 ~/vllm033/bin/python /tmp/gemm_cap_probe.py hipblaslt
PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=1 \
  PYTORCH_TUNABLEOP_FILENAME=/tmp/probe.csv ~/vllm033/bin/python /tmp/gemm_cap_probe.py tunable

# 生产调优（离线，服务停、拿 GPU 锁；TUNING=1 跑一个 32K，再 SIGTERM 退出写 CSV）
PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=1 \
  PYTORCH_TUNABLEOP_FILENAME=/home/magicdian/tunableop_rocm.csv ... vllm serve ...
# 之后把 PYTORCH_TUNABLEOP_TUNING 改成 0 重启

# 32K / 256K 基准
/tmp/qb.sh 32768 32 <label>
/tmp/qb.sh 262144 16 <label>
```
