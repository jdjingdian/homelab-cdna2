# Qwen4 200W 白天基线（2026-12-07）

## 配置

- 1M profile、chunk 8192、0.95、`max-num-seqs 1`，160W → **200W**
  （`sudo rocm-smi --setpoweroverdrive 200`）。
- union（Triton build）+ indexer（paged BN128，pack off）+ MoE tuned JSON
  （7392/676 专用 tile）+ TunableOp CSV（`tuning=0`）。
- TunableOp CSV 是 **160W 下**调的；200W 下重调是后续候选。
- 修复了一个启动脚本路径问题：环境指向 `tunableop_rocm.csv`，实际文件是
  `tunableop_rocm0.csv`；已复制成 `tunableop_rocm.csv` 并重启，确保 CSV 存在。

## 结果（200W）

| 场景 | TTFT | prefill | decode |
|---|---:|---:|---:|
| 32K 冷 | 4.60s | 7,089 | 90.7 |
| 32K 热 | 4.47s | **7,311** | 88.4 |
| 256K A | 37.8s | 6,850 | 88.5 |
| 256K B | 38.0s | 6,820 | 89.3 |
| **256K median** | **37.9s** | **6,835** | 88.9 |

- 200W 下 HBM 升温更快（A 后 76°C 起 B），256K 前仍保持 ≤85°C 再跑。
- 与 160W 全量（32K 5,981 / 256K 5,295）相比，200W 约 **+21% / +29%**。
- 32K 相比“缺 CSV”时的 7,276 只差 +0.5%，提示 200W 下 TunableOp 的
  160W CSV 收益可能被高时钟稀释；值得做一次 200W 专用重调。

## 后续

- 重新开启 **indexer top-k 融合/调优**（200W 下 A/B；保持 200W）。
- 200W 专用 TunableOp 重调（独立实验，CSV 版本锁需重建）。
- union 低重叠回退、MoE 持久化 grouped GEMM 仍是候选。
