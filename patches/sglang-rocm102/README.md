# SGLang ROCm 10.2 `gfx90a` 补丁序列

本目录包含基于上游 SGLang（[PR #55182](https://github.com/sgl-project/sglang/pull/55182) `87c7111d`）在单卡 AMD Instinct MI210（`gfx90a`，ROCm 10.2.0 / PyTorch 2.14.0 / Triton 3.9.0，禁用 AITER/FlyDSL）上的 12 个原子提交补丁（分支 `mi210-gfx90a-qwen4-p2`，HEAD `87387ccb`）：

| 序号 | 阶段 | 内容摘要 |
|---|---|---|
| `0001`–`0002` | Gate 0 | `sgl-kernel` `gfx90a` 编译适配（C++20 / 48KB LDS）、auto-triton、FP8 PLE decode、无 AITER 时的 quark import 保护 |
| `0003` | Phase 1 R1 | 纯 Triton BF16 MFMA QSA Indexer MQA（`triton_mqa.py`，替代退化 FP32 `einsum`，256K prefill `+22.5%`） |
| `0004` | Phase 1 R2 | MoE `tl.int32` AGPR 原地累加 + MI210 `triton_3_9_0` 双 `up`/`down` 调优 JSON（256K prefill `+13.1%`） |
| `0005` | Phase 1 R3 | 移植调优 PR `#55190` 原地 Split-K QSA decode + 预解析物理槽位 `R=2` Tile-Union prefill（省 `2.06 GiB` VRAM） |
| `0006` | Phase 1 R4 | 无屏障 HIP Decode HC Mix（替换 3 道 `acq_rel` 自旋屏障，4.50×）+ 移植 PR `#55191`（decode `+23.6%`） |
| `0007` | Phase 1 R5 | 位精确纯 `int32` 联合 K+V Triton FP4 伪量化（55.8×）+ 移植 PR `#55858` PLE gate + PR `#55192` 1-D M-RoPE |
| `0008` | Phase 1 R6 | Triton `M=1` 瘦 BF16 GEMV + 融合 `shared_expert_gate` Sigmoid-Mul（配合 ROCm 10.2 TunableOp CSV，decode `+36.1%`） |
| `0009` | Phase 2 R1 | HIP 融合 GDN `in_proj_qkvz+ba` + `N<=16384` 单归约 Skinny GEMV + Triton Router + split-D 小 `M` SiLU |
| `0010` | Phase 2 R2 | 单卡 `gfx90a` 零排序融合 Mega MoE INT8（`M<=6`, 独立 `2.09×`，W8A8 4K/32K decode 达 `105.5/104.5 tok/s`） |
| `0011` | Phase 2 R3 | 混合量化 `Routed-INT4-G128`（无借位 SWAR `sdot4` Mega MoE + `uint4` INT4→INT8 拆包 Prefill）+ `Dense-INT8` 三段专属核 + `compressed-tensors` 混合精度修复 |
| `0012` | Phase 2 R4 | 解锁 `gfx90a` DFlash2（`block_size=8`）全量 Target/Draft CUDA Graph + 纯 Triton verify 采样 + 融合 `DFlashGroupedConv+RMSNorm` |

## 应用方式

```bash
git clone https://github.com/sgl-project/sglang.git
cd sglang
git checkout 87c7111d
git am /path/to/homelab-cdna2/patches/sglang-rocm102/*.patch
```

配合 `scripts/sglang/tunableop-MI210-gfx90a-rocm10.2-200w.csv` 与 `configs/sglang/start-sglang-p2-*.sh` 即可复现全部 4 档实测。
