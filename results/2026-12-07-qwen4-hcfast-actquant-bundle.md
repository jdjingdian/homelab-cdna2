# 2026-12-07 Qwen4-35B-A3B — hc FAST + SiLU/int8-quant 打包（实验 #18，200W）

## 一句话结论

把两个已判负、但**逐位/≤1 ulp 等价**的改动打包上线：`VLLM_QWEN4_FUSED_MOE_ACTQUANT=1`
（实验 #17，silu+mul + per-token int8 quant 单 kernel，**bit-exact**）和
`QWEN4_HC_FAST=1`（实验 #7，combine_norm **bit-exact**、gate_mix ≤1 ulp）。同场 200W
A/B：**256K 6,917.7 → 7,014.6 median（+1.40%）**、32K 7,371.4 → 7,488.5（+1.59%），
过 1% 门限 → **采纳**。启动脚本默认已改为 `FAST=1`、`ACTQUANT=1`；“连续 <1%”计数
**5 → 0**。

## 1. 配置与生效确认

| 项 | 值 |
|---|---|
| GPU | MI210 PF，gfx90a，64GB HBM，**200W**（全程未改，`Max Graphics Package Power 200.0`） |
| 服务 | 1M profile，chunk 8192，0.95；union（Triton build）+ indexer BN128 + MoE 7392 BM64 / 676 BM32 + TunableOp CSV；+ 两个新 env |
| 两个开关 | `QWEN4_HC_FAST=1`（另加 `VLLM_QWEN4_HC_FAST` 别名）、`VLLM_QWEN4_FUSED_MOE_ACTQUANT=1` |

**生效证据（必须用 runtime log，不能只看 `/proc`）**：

```
[hc.py:28] Qwen4 HC fast path active: QWEN4_HC_FAST=1 VLLM_QWEN4_HC_FAST=1
[int8_utils.py:266] Qwen4 fused silu_and_mul+int8-quant active: shape=(65536, 1024) d=512 warps=1
[int8_utils.py:283] FUSED-CHECK rows=65536 d=512 int8_maxdiff=0 scale_maxdiff=0   (3/3)
```

**重要坑（修正 #17 的注记）**：`/proc/<EngineCore>/environ` **不可靠**——本次两个
开关都已生效（有 log），但 `/proc` 里只看到 `VLLM_QWEN4_FUSED_MOE_ACTQUANT=1`，
`QWEN4_HC_FAST` / `VLLM_QSA_UNION` / `VLLM_TUNED_CONFIG_FOLDER` 都不在里面（API 进程
的初始 env 是完整的）。vLLM 在运行时重建了 `os.environ`，`/proc` 反映的是 exec 时的
旧块。以后确认开关一律看模型侧的一次性 log（本实验给 hc 加了 `hc.py:28`，
actquant 有 `int8_utils` 的 log），不要用 `/proc` 下结论。

## 2. 同场 200W A/B

两臂各重启一次，配置只差这两个 env。32K 先 warmup、再取热样本；256K 每次前等
HBM ≤85°C（A 起始 64/72°C，B 起始 65/73°C，温度对齐）。

32K（32 output）：

| arm | 热样本 tok/s | median | TTFT |
|---|---|---:|---:|
| A 旧（两项都 0） | 7389.3 / 7367.6 / 7371.4 | **7371.4** | 4.42–4.43 s |
| B 包（两项都 1） | 7490.8 / 7488.5 / 7486.1 | **7488.5** | 4.36 s |

→ **+1.59%**（B 三次极差 0.06%，非常稳）。

256K（16 output）：

| arm | 样本 tok/s | median | TTFT |
|---|---|---:|---|
| A 旧 | 6941.4 / 6894.0 | **6917.7** | 37.33 / 37.58 s |
| B 包 | 7034.2 / 6995.0 | **7014.6** | 36.83 / 37.04 s |

→ **+1.40%**（目标指标，≥1% → 采纳）。

拆分参考（前两次实验同场）：actquant 单独 256K +0.47%（#17）、hc FAST 单独
160W 256K +0.85%（#7）；200W 下叠加实测 +1.40%，基本可加。

## 3. 正确性

| 项 | 结果 |
|---|---|
| actquant（#17） | int8 / scale maxdiff **0**（离线 6 种 shape × 5 种幅值 + 服务内 65536 行） |
| hc `combine_norm` FAST | **逐位相等**（M=1/4/16/64/256/976/2112/7392 全部 `cm_bit=True`）；M≥2112 **1.37–1.38×** |
| hc `gate_mix` FAST | 15,138,816 元素里 **604 个不同**；|diff| 全部 ≤ 2^-8（3.906e-3）；最差样本都是 |v|∈[0.25,0.72] 的 **±1 ulp**（例 −0.54297 vs −0.53906）；少量近零/相消元素相对误差更大但绝对值同样 ≤3.9e-3 |
| greedy smoke（4K，32 token） | 包臂 3/3 `'17B: SR-IOV ...'`；旧臂此前的 3/3 是 `' SR-IOV ...'`。首 token top-2 = `1` −1.126 / `0` −2.001（margin 0.875 nats），属于台账已记录的跨重启 near-tie（同一份代码在 #17 里也两种续写都出现过）；两个 op 本身均位精确/≤1 ulp |

注：gate_mix 的“≤1 ulp”按元素绝对值计（#7 的口径）；严格按每元素相对 ulp 看，近零
元素的相对差可到几十 ulp，但绝对差 ≤2^-8，且只占 4e-5。

## 4. 采纳与回退

- **采纳**：`/home/magicdian/start-qwen4-160w.sh` 的 `FAST`、`ACTQUANT` 默认值改为
  **1**；另导出 `VLLM_QWEN4_HC_FAST=$FAST`（别名，防止非 `VLLM_` 前缀变量在
  某些路径丢失）。
- 回退（任一项）：
  ```bash
  FAST=0 ./start-qwen4-160w.sh          # 只关 hc FAST
  ACTQUANT=0 ./start-qwen4-160w.sh      # 只关 actquant
  FAST=0 ACTQUANT=0 ./start-qwen4-160w.sh
  ```
  彻底还原源码：`ops/hc.py` ← `hc.py.bak.20261207-hcfast`（FAST 代码本身来自 #7，
  默认逻辑不变）；int8_utils/fused_moe/triton_moe ← `*.bak.20261207-elemfuse`。
- 备份：`hc.py.bak.20261207-elemfuse18`（本实验前的 hc.py）、
  `start-qwen4-160w.sh.bak.20261207-elemfuse18`。

## 5. 服务状态（实验结束）

- 生产：union build + indexer BN128 + MoE tuned + TunableOp CSV，chunk 8192、1M、0.95；
  `FAST=1 ACTQUANT=1`（默认），两条 fast path log 均出现；**200W 未改**。
- `GPU KV cache size: 1,137,527`（≥1M）；`/health` **200**；1 APIServer + 1 EngineCore。
- 复测 32K：7,174（重启后首个，爬升中）→ **7,529.9**（热），与 A/B 的 7,488 一致。
- `dmesg | grep -ciE "amdgpu.*(fault|error)"` = **0**；GPU 锁已释放。

## 6. 产物

- `patches/qwen4-elemfuse/qwen4-elementwise-fusion.diff`（#17：actquant，本实验沿用）
- `patches/qwen4-elemfuse/qwen4-hc-fast-alias.diff`（hc.py：`VLLM_QWEN4_HC_FAST`
  别名 + 一次性 log；完整文件 `patches/qwen4-hc-fast.py` 已同步）
- `patches/qwen4-elemfuse/qwen4-start18.diff`（启动脚本：两个默认值 + 别名导出）
- `scripts/verify_qwen4_hc_gate_ulp.py`（gate_mix 真实 ulp 距离）、
  `scripts/inspect_qwen4_hc_gate_diff.py`（最差元素样例）
- `scripts/ab17_bench.py`（HBM 门控 A/B driver）、
  `scripts/{bench,verify}_qwen4_fused_silu_quant.py`（#17）

## 7. 复现

```bash
FAST=0 ACTQUANT=0 ./start-qwen4-160w.sh    # arm A
FAST=1 ACTQUANT=1 ./start-qwen4-160w.sh    # arm B
python3 scripts/ab17_bench.py A18 32k 3 ; python3 scripts/ab17_bench.py A18 256k 2
# 生效检查（runtime log，不是 /proc）
grep -E "HC fast path active|fused silu_and_mul" /tmp/qwen4-ab18-B.log
# 等价性
python3 patches/qwen4-hc-verify.py ; python3 scripts/verify_qwen4_hc_gate_ulp.py
```
