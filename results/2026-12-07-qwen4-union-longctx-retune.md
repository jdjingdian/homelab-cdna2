# 2026-12-07 Qwen4-35B-A3B — union 长上下文重调 / split-K 评估（实验 #2）

## 一句话结论

长上下文下 **tile 参数没有可上线的提升**：BN∈{32,64,128} × warps∈{2,4,8} ×
stages∈{1,2} 全扫后，一旦按真实（分散 block）gather 建模，**当前默认
`r=2 / BN=32 / w=2 / s=1` 就是 36 个组合里的最优**；早期合成数据里看到的
w=4 +10–15% 是“连续 block 合并访问”的假象。w=4 上线实测端到端 **−4%**
（32K 5,262 vs 5,480；128K 4,781 vs 5,006），已回退。split-K 未做：kernel
是 gather 带宽受限，split-K 只会增加读流量。

## 设计

被调 kernel：`patches/qsa_union.py`（= venv 里 `ops/qsa_union.py`，md5
`7097eb82`）。当前生产默认 `r=2, block_n=32, num_warps=2, num_stages=1`。

离线微基准 `scripts/bench_qsa_union_longctx.py`（新增）：

- T=7392（真实尾 chunk）与 T=8192（256K 的 31/32 个 chunk 都是这个尺寸）。
- R∈{2,4}；每行 512 个唯一 block（2048 token）；并集长度 2048/3072/4096
  token，对应 union/row = 1.0×/1.5×/2.0×。真实 2112 行 dump 的实测重叠是
  R=2→1.37×、R=4→2.02×，所以 1.5× 是最贴近的工况。
- 扫 BN∈{32,64,128} × warps∈{2,4,8} × stages∈{1,2}（36 组合，stages 需要
  给 launcher 传参；生产里它是硬编码 1）。
- 两种数据布局：
  - **连续（contiguous）**：每个 tile 的 block 是连续 id，K/V gather 几乎
    全合并；
  - **分散（scatter）**：每行从 16,384 个 block 里随机抽 512 个（并按给定
    重叠度共享），block table 用随机置换映射到物理页 —— 这才是 indexer
    真实的选择形态。
- 计时：`triton.testing.do_bench(warmup=50, rep=500)`，build（`_build_union`
  torch 版）单独计时，`net = kernel + build`。
- 正确性：与 `qsa_sparse_paged_attention`（per-row 原 kernel）比 maxerr；
  另用 fp32 手算参考判定谁偏离；真实 dump `/tmp/qsa_l3.pt` 复核。

## 扫描结果一：连续布局（初版，误导）

T=7392，R=2，相对当前配置（kernel+build）：

| 并集 | per-row | 当前 w2 kernel / net | 最优 | 相对当前 |
|---|---:|---:|---|---:|
| 1.0× (2048) | 38.8ms | 19.7 / 22.1ms | BN32 w4 | 17.2 / 19.9ms | **+10.0%** |
| 1.5× (3072) | 40.5ms | 30.2 / 32.8ms | BN32 w4 | 25.5 / 28.2ms | **+14.2%** |
| 2.0× (4096) | 44.4ms | 43.4 / 46.1ms | BN32 w4 | 34.9 / 39.0ms | **+15.3%** |

T=8192 同样：1.5× 时 w2 35.8ms → w4 29.8ms（+15.7%）。

其它组合全部更差：BN=64/128 −5~−30%（BN=64/128 + stages=2 直接编译失败，
shared memory 66–135KB > 64KB）；warps=8 −25~−45%；stages=2 在 BN=32 也慢
20–40%。**num_stages=1 是唯一正确选择。**

## 扫描结果二：分散布局（真实形态）

T=8192，R=2：

| 并集 | per-row | BN32 w2（当前） | BN32 w4 | w4 相对 |
|---|---:|---:|---:|---:|
| 1.0× | 36.9ms | **18.5ms** | 21.4ms | −16.5% |
| 1.5× | 41.8ms | **27.8ms** | 31.2ms | −12.0% |
| 2.0× | 44.8ms | **38.3ms** | 40.8ms | −6.4% |

完整 36 组合扫描（T=8192，分散）：**R=2 三个重叠度下最优配置都是当前默认
BN32/w2，增益 0.0%**。R=4 在自身最优（w4）下比 R=2 当前配置更快的情况只出现
在 2.0× 重叠（38.3ms vs 46.7ms），但真实 R=4 虽为 2.02×、R=2 只有 1.37×，
对应到同一张表是 R=2≈31ms 对 R=4≈38ms，R=2 仍更优。

### 为什么两种布局结论相反

kernel 是 **gather 带宽受限**，不是算力/占用率受限：

- T=8192、1.5× 时 w2 用 28ms 读 K+V ≈ 25GB → 约 900GB/s，接近 MI210 可达
  带宽的 70%；而 tensor core 利用率只有个位数 TFLOPS。
- 连续布局里 K/V 读几乎全合并、且部分命中 L2（每 tile 工作集 ~8MB），
  增加 warps 能提高 MLP、藏延迟 → w4 更快。
- 分散布局里每次 gather 都跨页，L2 几乎全 miss，warps 越多反而让读队列
  更拥塞 → w2 更快。
- 真实 indexer 选出的 512 个 block 散落在整个前缀上（32K≈31 页、256K≈246
  页），属于后者。R=4 的 2× 读流量被吃掉也是同一个原因。

## 端到端

机器状态在同一小时内会漂移（同一配置 32K 曾测到 5,153 与 5,480），所以全部
做了同场 A/B；HBM memory temp 每次记录，32K/128K 起始 ≤82–84°C，256K 起始
≤85°C。

| 指标 | w2（当前/恢复后） | w4（试上线） | 结论 |
|---|---:|---:|---:|
| 32K | **5,480**（6 次：5,496/5,531/5,464/5,434/5,481/5,431） | 5,262（5,281/5,242；首次 4,607 含 JIT） | w2 **+4.1%** |
| 128K | **5,006**（5,069/4,942） | 4,781（4,871/4,781/4,656） | w2 **+4.7%** |
| 256K | **4,480 median**（3,479/4,480/4,681） | 未测（已判定回退） | 与台账 4,393 噪声内 |

- 32K 的 w2 数值（5,480）与台账基线 5,590 差 2%，属于当前机器状态；实验
  开始时那次 5,153 是微基准连续跑热后的读数，不能当基线。
- 256K 第一个 run（冷却后）恒定慢 20–25%（75s vs 56s，低时钟爬升），
  这是测量协议问题，取后续 run 为稳态。
- 128K 单次就能把 HBM 从 80°C 推到 96°C，`≤85°C` 只能约束起始温度；所以
  128K/256K 的 ±5% 比较必须在同一会话、同一热历史下做。

## 质量门

| 检查 | 结果 |
|---|---|
| 服务内 `VLLM_QSA_UNION_CHECK=1`，32K | `t=7392 chunk_start=7392 max=0.015625 mean=3.4678e-05` |
| 真实 dump（2112 行，离线，与生产 wrapper 逐字节同） | union vs per-row **maxerr 0.00098**（1 bf16 ulp） |
| fp32 手算参考（合成数据） | per-row 0.00049，union 0.00098 → 两者都对，差异仅来自 online softmax 归约顺序 |
| greedy 噪声底（同配置同 prompt 连跑两次） | **首 token 就不同**：`\n\n#  SR-IOV` vs `1. SR-IOV` |
| greedy 固定 prompt | `lpa` → `2018-08-02 14:27 lpa: SR-IOV is a PCIe standard...`（此前记录是 `2020-03-10 lpa: ...`） |

- 0.015625 = 2 个 bf16 ulp，与 2026-12-07 质量门完全一致，union 未被改动，
  数值等价性复现。
- **greedy 文本不能用来归因**：同一配置重复运行首 token 即不同（实验 #1 已
  指出 `top_k_per_row_decode` 顺序随显存分配历史变化）。所有输出都是合理的
  SR-IOV 续写，无退化。
- 副产品（排障坑，已写进脚本注释）：union kernel 的 `TOPK_BLOCKS` constexpr
  是 **token 槽位数 2048**，不是 block 数 512。自己写 launcher 时若传 512，
  tail pass 会去读 `logical_indices[:, 512:515]`（block token），把 3 个 token
  重复计入，maxerr 从 0.001 膨胀到 0.085；生产 wrapper 传的是 `width-3`，正确。

## split-K：为什么本轮不做

- union 是带宽受限（上面 900GB/s 的证据）。split-K 把同一批 K/V 再读一遍，
  只会**增加**流量；它解决的是“并行度不足 + 延迟受限”，而 T=8192/BN=32 时
  已有 `ntiles×2 = 8192` 个 program 跑在 104 个 CU 上（79 波），并行度不是
  瓶颈。
- 真正能降时间的方向是**减少读**：按 tile 的重叠度在 R=1/R=2 之间回退
  （低重叠 tile 走 per-row split-K）、或把 `_build_union` 的 torch 实现换成
  Triton（现在 2.3–3.3ms / 每 chunk，占 union 的 8–10%）。
- 如果后续要做 split-K，建议先做上面的“低重叠回退”，两者是同一类收益。

## 文件

- 新增 `scripts/bench_qsa_union_longctx.py`：长上下文扫描（sweep/quick/real
  三个模式；`BENCH_T`、`BENCH_SCATTER`、`BENCH_SPREAD` 环境变量控制 T 和
  数据布局）。VM 上同名 `/home/magicdian/bench_qsa_union_longctx.py`。
- 新增 `scripts/diag_real_tail.py`、`scripts/diag_union_synth.py`：定位
  偏差来源（真实 dump 的 tail 槽 / fp32 手算参考）。
- `patches/qsa_union.py`：**未改动**（试上线 w4 后又 `git checkout` 回原样，
  md5 `7097eb82`）。
- venv：`ops/qsa_union.py` 已恢复原文件（md5 `7097eb82`），实验期间的
  `qsa_union.py.bak.warps.20261206` 已删除。
- 服务：`/tmp/qwen4-1m-final.log`，union+indexer（`VLLM_QSA_UNION=1`、
  `VLLM_QSA_INDEXER_GEMM=1`、`VLLM_QSA_INDEXER_PACK=0`），chunk 8192、0.95、
  160W；`/health` 200，`GPU KV cache size: 1,139,620`。

## 结论 / 下一步

1. **保持** `r=2 / BN=32 / w=2 / s=1`；stages 保持 1（2 在大 BN 上编译不过且
   全面更慢）。
2. 台账 #2 记为本轮 **<1%（0%）**，计入“连续 <1%”计数。
3. union 剩余的真实杠杆是降流量和降 build 成本，不是 tile 形状：
   - 按 tile 重叠度回退 per-row（低重叠 tile 少读 2×）；
   - `_build_union` 换成单 launch Triton（省 2.3–3.3ms/chunk）；
   - 然后才考虑 split-K。
4. 测量协议建议（供后续实验）：同一指标必须同场 A/B；32K 是最稳定的判据
   （6 次极差 1.8%），128K/256K 必须记录整段热历史，256K 丢掉冷却后第一个 run。
