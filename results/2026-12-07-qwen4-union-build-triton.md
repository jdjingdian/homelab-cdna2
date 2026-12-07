# 2026-12-07 Qwen4-35B-A3B — union build 内核化（Triton，bit-exact）

实验 #8（台账 #7）。`_build_union` 从 15 个 torch 算子换成 **单 launch Triton**，
输出与 torch 版 **逐字节相等**；build 2.345 → **0.275 ms**（nt=3696，8.5×），
160W 同场 A/B **32K +2.15% / 256K +2.66%**，已上线（`VLLM_QSA_UNION_BUILD=1`）。

## 1. 设计与实现

`_build_union(blocks, r)`：`blocks` 是 `[T, 512]` int32，按 `r=2` 折成 `nt=T/2`
个 tile，每 tile 1024 个 block id。原实现在每层每 chunk 走
`sort → cat/full → cumsum → scatter → gather → repeat_interleave`，实测
**2.345 ms（T=7392）**，10 层 × 4 chunk ≈ 90 ms / 32K 请求。

新 kernel（`patches/qsa_union.py`，一个 program / tile，`num_warps=4`）：

1. `key = (block + 1) * CAP + slot`（int32；1M 上下文 block < 2¹⁸，CAP≤2048 →
   2.7e8 < 2³¹）。**编码进 key 后 `tl.sort` 同时给出排序和置换**，无需 argsort。
   `-1` 编码成 `key == slot`，排序最前、解码回 -1，与 torch 一样被丢掉
   （torch 的 `valid[0] == (vals[0] != -1)` 正是这个行为）。
2. `prev = tl.gather(val, offs-1)`，`valid = val != prev`（`prev[0] = -1`）；
   `pos = cumsum(valid) - 1`，`total = sum(valid)`。重复值保留“首次出现”的 rank，
   与 torch 的 `cumsum(valid)-1` 完全一致。
3. 直接写 `u4`：`u4[4·pos + q] = val·4 + q`（mask `valid`）；未用尾部写
   `-4,-3,-2,-1`（torch 那边是 `u = -1` 再 `*4+arange(4)`）。
4. `mt` 由调用方 `torch.zeros` 预清零，kernel 只把 **每个 lane**（含重复值）的
   `(src_row, pos)` 4 字节写成 1。
5. **torch 的 `pos=-1` 溢出 bug 也复现**（`SPILL=1`）：torch 里 `-1` padding
   的 `pos=-1` 会写到本段前一个字节；tile 0 / row 0 因 Python 负索引写到整个
   `m` 的最后一个字节。这些字节 attention kernel 永远不读，但复现后 `mt`
   **整块逐字节相等**。

没有 host sync：`lengths` 由 kernel 写设备张量，输出全部原地写。
`VLLM_QSA_UNION_BUILD=1` 切 Triton，默认 **0**（保守）；非 CUDA / cap 非 2 的幂
自动回落 torch 实现。

## 2. 正确性（逐位）

`patches/bench_qsa_union_build.py`（VM 同名 `/home/magicdian/`），逐元素对比
`u4 / mt / lengths`：

| 用例 | tiles | lens min/med/max | diff u4 | diff mt（全块） | diff mt（读取区） | diff len |
|---|---:|---|---:|---:|---:|---:|
| 真实 dump（T=2112，`/tmp/qsa_l3.pt`） | 1056 | 2320/2808/3452 | 0 | 0 | 0 | 0 |
| synth 满上下文（T=7392） | 3696 | 2796/2808/2808 | 0 | 0 | 0 | 0 |
| synth 早期 chunk（T=8192，大量 -1） | 4096 | 16/2808/2808 | 0 | 0 | 0 | 0 |
| synth 行内重复 +30% | 3696 | 2328/2432/2520 | 0 | 0 | 0 | 0 |
| 全 -1（total=0 的 tile） | 512 | 0/0/0 | 0 | 0 | 0 | 0 |
| synth 最大 block id（262143） | 512 | 2164/2264/2380 | 0 | 0 | 0 | 0 |

- “diff mt（全块）”包含 `SPILL` 复现的溢出字节，也是 0。
- union attention 端到端：用真实 logical_indices dump 构造
  `q[16,256]`/`k,v[256,128,2,256]`，`VLLM_QSA_UNION_BUILD=0/1` 各跑一次
  `qsa_sparse_paged_attention_union`：
  - T=2112：**bit_equal=True，maxerr=0**
  - T=7392（dump 复制 4 份）：**bit_equal=True，maxerr=0**
- 服务内 `VLLM_QSA_UNION_CHECK=1`（Triton build 上线后）：32K 请求
  `t=7392 chunk_start=7392 max=0.015625 mean=3.41964e-05`，与基线
  `0.015625 / 3.4678e-05` 完全一致（2 bf16 ulp）。union kernel 本身未改动，
  所以“vs per-row 原 kernel ≈1 ulp”的旧结论原样成立。

## 3. 微基准（median of 200，含输出分配）

| 规模 | torch _build_union | Triton w4 | Triton w8 | 加速 |
|---|---:|---:|---:|---:|
| nt=338（T=676） | 0.784 ms | **0.048 ms** | 0.053 | 16.2× |
| nt=1056（T=2112，真实 dump） | 0.966 ms | **0.097 ms** | 0.109 | 10.0× |
| nt=3696（T=7392，真实 chunk） | **2.345 ms** | **0.275 ms** | 0.319 | **8.5×** |
| nt=7392（T=14784） | 4.314 ms | **0.532 ms** | 0.619 | 8.1× |

目标 <0.5 ms 达成（真实规模 0.275 ms）。余下时间主要是写 60 MB `u4` + 零化
30 MB `mt`（约 100 µs，接近带宽下限），sort 本身已不是瓶颈。`w4` 全面优于
`w8`（3696 tiles 时 0.275 vs 0.319）。

## 4. 同场 E2E A/B（160W，各重启一次）

启动脚本同一份，`UNION_BUILD=0/1`；每次重启后 32K×4 + 256K×3，256K 每次前
HBM memory ≤85 °C。

| 指标 | A：torch build | B：Triton build | 增益 |
|---|---:|---:|---:|
| 32K（tok/s） | 5156.8 / 5874.0 / 5855.3 / 5832.8 | 4796.2 / 5994.8 / 5981.1 / 5962.9 | — |
| 32K 热中位（run2–4） | **5855.3**（起始 74/75/76 °C） | **5981.1**（76/77/78 °C） | **+2.15%** |
| 256K（tok/s） | 5252.6 / 5157.6 / 5132.3 | 5371.1 / 5294.9 / 5275.8 | — |
| 256K median | **5157.6** | **5294.9** | **+2.66%** |

- 两臂的第一个 32K 都偏慢（A 5157 是冷时钟；B 4796 是 **Triton JIT 编译**，
  ttft 6.81 s vs 热态 5.45 s）。Triton 编译缓存（`~/.triton/cache`）落盘后
  重启不再付这个成本（最终服务首次 32K 已到 5873.6）。
- B 的运行温度反而高 2 °C，增益没有被温度优惠放大。
- 与预估一致：每请求省 40 次 build × 约 2.07 ms ≈ 83 ms（32K），
  按 5.86 s 的 prefill 是 1.4%；实测 2.15%，多出的部分来自少掉 torch
  build 的三块大中间张量分配/回收（缓存分配器抖动）。

## 5. 质量门

| 检查 | 结果 |
|---|---|
| 算子级 u4/mt/lengths | **全 0 diff**（6 组用例，含真实 dump、全 -1、溢出字节） |
| union attention（真实 dump） | 新旧 build **bit_equal，maxerr 0** |
| 服务内 union check（真实 32K） | max **0.015625**（2 bf16 ulp）/ mean 3.42e-05，与基线一致 |
| greedy smoke（4K，32 tok，arm B） | 两次都连贯（`1. SR-IOV is a PCIe standard…` / `128-bit AES-XTS…`）；同配置复跑本来就换首 token（台账 #2 噪声底） |

bit-exact 改动，token 级 A/B 无需归因：union kernel 的输入逐字节相同，输出必然相同。

## 6. 上线方式 / 回退

- 代码默认 **0**（`VLLM_QSA_UNION_BUILD=0` 仍走 torch 实现，逐字未动）。
- 启动脚本 `/home/magicdian/start-qwen4-160w.sh` 新增
  `UNION_BUILD=${UNION_BUILD:-1}`（备份 `*.bak.20261207-buildtriton`），
  生产服务现在通过它带 `VLLM_QSA_UNION_BUILD=1`。
- 回退：`UNION_BUILD=0 /home/magicdian/start-qwen4-160w.sh`。
- venv `ops/qsa_union.py` 备份 `qsa_union.py.bak.20261207-buildtriton`
  （md5 `7097eb82` = 原生产版本）。

## 7. 风险 / 注意

- **首次调用有 JIT**（约 +1.4 s 到首个请求的 ttft），缓存落盘后消失。清空
  `~/.triton/cache` 或换 venv 会重新付一次。
- `SPILL=1` 复现了 torch 的负索引溢出写法；如果将来 torch 版被修掉，两边
  会在这些**永不读取**的字节上分叉（读取区仍逐位相等），届时把 `SPILL` 关掉。
- key 编码依赖 `block < 2¹⁸`（1M context 上限）和 `CAP ≤ 2048`；超出时编码会
  溢出 → 调用处已用 `cap` 是否 2 的幂做守卫，非 2 的幂回落 torch。
- kernel 每个 tile 固定 sort 1024 个元素；若将来 `r` 增大到 4（CAP=2048），
  sort 成本约 2.2×（仍是单 launch，预计 <0.6 ms / chunk）。

## 8. 服务状态（实验结束）

- 生产：union+indexer + Triton build + MoE tuned JSON + TunableOp CSV，
  chunk 8192，1M profile，0.95，**160W 未改**（`Max Graphics Package Power 160.0`）；
  `/health` 200；`GPU KV cache size: 1,137,527`。
- 1 APIServer + 1 EngineCore；`dmesg` amdgpu fault/error **70**（实验前后一致）；
  GPU 锁已释放。
- 复测（最终生产进程）：32K **6,081.5 / 6,059.9 / 6,040.2 tok/s @69/71/73 °C**
  —— 明显落在 arm B 区间而不是 arm A（5,855 @74–76 °C），确认生产走的是
  Triton build。

## 9. 产物

- `patches/qsa_union.py` — 完整文件（Triton kernel + `_build_union_triton` +
  默认 torch 的 dispatcher）；`patches/qsa-union-build-triton.diff` — 相对原文件
- `patches/bench_qsa_union_build.py` — 6 组逐位对比 + 4 档微基准 + attention 等价
- venv：`ops/qsa_union.py`（备份 `*.bak.20261207-buildtriton`）；
  `start-qwen4-160w.sh`（`UNION_BUILD` 默认 1）

## 10. 复现

```bash
# 逐位 + 微基准 + attention 等价
cd /home/magicdian && LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib64 \
  ./vllm033/bin/python bench_qsa_union_build.py

# A/B
UNION_BUILD=0 ./start-qwen4-160w.sh    # arm A
UNION_BUILD=1 ./start-qwen4-160w.sh    # arm B（当前生产）
./vllm033/bin/python bench_qwen4_ctx.py 32768  n-x 32
./vllm033/bin/python bench_qwen4_ctx.py 262144 n-y 16
```
