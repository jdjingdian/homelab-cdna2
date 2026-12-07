# 2026-12-07 Qwen4-35B-A3B — 200W 专用 TunableOp 重调（实验 #11）

## 一句话结论

200W 下重新调优 dense GEMM TunableOp **对端到端无收益（<1%）**：32K 热
7,308 → 7,313（+0.07%），256K median 6,819 → 6,805（−0.21%，噪声内）。
新 CSV 覆盖了主导的 M=7392 全部 12 条 shape，但其中多数选择与 160W CSV
相同，换库的几个小 shape 占比 <1%。**回退到 160W CSV**，生产配置不变。

## 环境 / 配置

| 项 | 值 |
|---|---|
| GPU | MI210 PF，gfx90a，64GB HBM，**200W**（`Max Graphics Package Power 200.0`，全程未改） |
| 服务 | 1M profile，chunk 8192，0.95，`max-num-seqs 1`；union（Triton build）+ indexer（paged BN128）+ MoE tuned JSON + TunableOp |
| torch / ROCm | 2.13.0+git733fca1，HIP 7.2.53211，`/opt/rocm-7.2.4` |
| 时间 | 2026-12-07 05:00–05:50 UTC，GPU 锁持有，全部串行 |
| 旧 CSV（生产） | `/home/magicdian/tunableop_rocm0.csv`（= `tunableop_rocm.csv` 副本），71 行，md5 `04d3b953989bcd1b34de03b3613d3884`，160W 下调 |
| 新 CSV（本次） | `/home/magicdian/tunableop_rocm_200w0.csv`，58 行 / 4968 B，md5 `789197930f8e190209852edc9b9f85ab` |

`PYTORCH_TUNABLEOP_FILENAME=/home/magicdian/tunableop_rocm_200w.csv` 时
TunableOp 自动追加 device ordinal，实际读写 `..._200w0.csv`（与生产同规则）。

## 1. 200W 调优（TUNING=1）

| 阶段 | 结果 |
|---|---|
| 启动（含 startup dummy shape 调优） | model load 到 `Application startup complete` ≈ 8.5 min；启动阶段已写出 19 行（5 validator + 14 GEMM） |
| **首个 32K 请求**（prompt 32,663 token） | **ttft 692.13 s（≈11.5 min）**；160W 时为 813 s，**快约 15%** |
| 额外 prompt 长度 | **未跑**（覆盖分析见下；256K 与 32K 的满 chunk 同 shape） |
| 调优总计占用 | ≈ 20 min（远小于 30 min 上限，未触发 kill） |
| 结束后关闭方式 | SIGTERM（graceful），CSV 落盘 58 行 |

### CSV 覆盖（M 取 TN 描述符第 2 个数）

| M | 新 200W（条数） | 旧 160W（条数） |
|---:|---:|---:|
| 1 | 4 | 5 |
| 16 | 2 | 2 |
| 976 | — | 12 |
| 977 | — | 12 |
| 983 | 12 | — |
| 2,112 | 12 | 12 |
| 7,392 | 12 | 12 |
| 8,192 | 11 | 11 |
| **合计 GEMM** | **53**（46 Gemm + 7 Default） | **66**（55 Gemm + 11 Default） |

- 主导 shape **M=7392 的 12 条全部覆盖**：32K 的 3 个满 chunk（8192→M=7392）
  与 256K 的 31 个满 chunk 都命中；32K tail（8,082 token）落在 M=983/2112
  附近，已覆盖。
- 256K（261,139 token）尾部 7,187 token 的 tail M 与 32K 不同，两套 CSV 都
  未覆盖 → 走 `Default`（= hipBLASLt baseline），对 A/B 两臂完全一致且时间占比
  极小，不构成回归。
- 新 CSV 少的 976/977 是旧会话另一个 prompt 长度留下的小 tail（每条 <0.65 ms），
  与当前 32K/256K 路径无关。
- **M=7392 的选择变化**：`256×8192`、`640×2048`、`1024×2048`、`10240×2048`、
  `2048×4096` 换到了另一个库/变体；`12288×2048`、`9216×2048`、`8192×256`、
  `2048×512`、`256×2048`、`64×2048` 不变。换库项 E2E 影响在噪声内。

## 2. 同场 A/B（TUNING=0，200W，05:32–05:43）

两臂各重启一次（Arm A = 旧 160W CSV，Arm B = 新 200W CSV），括号内为起始
HBM memory 温度。

### 32K（32 output，prefill tok/s）

| arm | run1 | run2 | run3 | 热 median（run2/3） |
|---|---:|---:|---:|---:|
| A 旧 160W CSV | 7,138.4 (59°C，冷) | 7,305.4 (63°C) | 7,310.6 (64°C) | **7,308.0** |
| B 新 200W CSV | 6,634.4 (59°C，冷) | 7,318.5 (62°C) | 7,307.9 (64°C) | **7,313.2** |

Δ(B/A) = **+0.07%**（噪声）。两臂 run1 都受首请求一次性开销影响，取 run2/3。

### 256K（16 output，prefill tok/s）

| arm | run1 | run2 | run3 | median |
|---|---:|---:|---:|---:|
| A 旧 160W CSV | 6,855.6 (65°C) | 6,819.1 (72°C) | 6,786.2 (74°C) | **6,819.1** |
| B 新 200W CSV | 6,855.7 (65°C) | 6,804.5 (72°C) | 6,783.3 (76°C) | **6,804.5** |

Δ(B/A) = **−0.21%**（噪声）。同起始温度对齐：

| 起始 HBM | A 旧 | B 新 | Δ |
|---:|---:|---:|---:|
| 65°C | 6,855.6 | 6,855.7 | +0.00% |
| 72°C | 6,819.1 | 6,804.5 | −0.21% |
| 74/76°C | 6,786.2 | 6,783.3 | −0.04% |

decode：A 80.7–82.7 tok/s，B 81.1–83.1 tok/s，无差异。

## 3. 质量

| 检查 | 结果 |
|---|---|
| 4K greedy（tag `QAB`，32 token） | A/B **逐字相同**：`" SR-IOV is a PCIe standard for hardware virtualization. It allows one physical device to present multiple virtual functions, each with its own configuration space and BAR"` |
| 32K greedy（32 token） | A/B 在第 4–5 token 后分叉；**B 同配置连跑 3 次得到 3 种不同续写**（`# QEMU 10.2 发布，支持 Armv9.3-A…` / `# SR-IOV and VFIO…` / ` # SR-IOV\n\n## Overview…`）→ 已知 32K top-k near-tie 噪声底，非新 CSV 引入 |
| 数值 | TunableOp 只做等价库选择（bf16 ≤1 ulp），未改任何选择/路由逻辑 |

## 4. 结论 / 风险

- **不采纳（<1%）**：新 200W CSV 与旧 160W CSV 在 200W 下 E2E 等价。
  生产继续使用 160W CSV（`tunableop_rocm.csv` → 读 `rocm0.csv`），启动脚本未改。
- 原因：时间由 M=7392 的大 GEMM（12288 / 9216 / 10240 / 2048×4096 等）主导，
  这些 shape 的 160W 选择在 200W 下仍是最优或与最优差在噪声内；少数换库项
  kernel 差异 <1–2%，被 E2E 稀释。
- 风险：无。旧 CSV 与启动脚本 md5 与备份一致；新 CSV 只写在新文件。
- `/home/magicdian/tunableop_rocm_200w0.csv` 保留供将来参考（200W 常驻 / 升级
  torch 后重调），生产不引用。**未复制到仓库 `scripts/`**（未采纳）。
- 备份：`tunableop_rocm.csv.bak.20261207-200wtune`、
  `tunableop_rocm0.csv.bak.20261207-200wtune`、
  `start-qwen4-160w.sh.bak.20261207-200wtune`。

## 5. 服务状态（结束时）

- 生产 = 旧 160W CSV + union build + indexer + MoE tuned JSON，**200W**，
  chunk 8192，0.95，1M profile。
- `/health` **200**；`GPU KV cache size: 1,137,527`；1 APIServer + 1 EngineCore。
- 32K 冒烟 7,161 tok/s（59°C 冷起，与冷 run 一致）。
- `dmesg` 中 `amdgpu.*(fault|error)` 计数 **84（实验前后一致，无新 fault）**。
- GPU 锁 `/tmp/qwen4-gpu.lock` 已释放；未 reboot；功耗墙保持 200W。

## 6. 复现

```bash
# 200W 调优（服务停、拿锁；TUNING=1 跑一个 32K 后 graceful SIGTERM）
PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=1 \
  PYTORCH_TUNABLEOP_FILENAME=/home/magicdian/tunableop_rocm_200w.csv \
  <start-qwen4-160w.sh 的其余 env> ./bin/vllm serve ... 
/home/magicdian/vllm033/bin/python /home/magicdian/bench_qwen4_ctx.py 32768 n-tune 32

# A/B：Arm A 用 start-qwen4-160w.sh（旧 CSV）；Arm B 同样启动但
#   PYTORCH_TUNABLEOP_TUNING=0 PYTORCH_TUNABLEOP_FILENAME=/home/magicdian/tunableop_rocm_200w.csv
/tmp/qb.sh 32768 32 A32-1
/tmp/qb.sh 262144 16 A256-1
# 质量
/home/magicdian/vllm033/bin/python /home/magicdian/quality_ab.py 4096 QAB 32
```
