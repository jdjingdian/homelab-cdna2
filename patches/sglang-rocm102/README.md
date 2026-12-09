# SGLang ROCm 10.2 `gfx90a` 补丁序列

本目录包含面向单卡 AMD Instinct MI210（`gfx90a`，ROCm 10.2.0 / PyTorch 2.14.0 / Triton 3.9.0，禁用 AITER/FlyDSL）的 **14 个原子提交补丁**，现已全部合并并维护于基于上游 SGLang `main` 的公开分支：

- **上游追踪分支**：[`jdjingdian/sglang@mi210-gfx90a`](https://github.com/jdjingdian/sglang/tree/mi210-gfx90a)（基线 `main` `70a304dcfd`，当前 HEAD `c79830bfaa`）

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
| `0013` | `main` 移植 | 移植 QSA 多组 pending ring（`qsa_ring_size` 支持 DFlash2 `block_size=8`）、接入 Qwen4 `aux_hidden_states` 捕获、修复 `quark` `use_aiter()` 保护（`4343eabcbd`） |
| `0014` | `main` 移植 | 在 `serving_chat.py` 为 `qwen4` 推理/工具解析器设置 `skip_special_tokens=False`，避免 `Qwen4Tokenizer` 剥离 `</think>` / `<tool_call>`（`c79830bfaa`） |

## 使用方式

推荐直接克隆已整合全部 14 个提交的 fork 分支：

```bash
git clone -b mi210-gfx90a https://github.com/jdjingdian/sglang.git
```

如需离线重放补丁序列：
- `0001..0012` 基于 PR `#55182`（`87c7111d`）生成；
- `0013..0014` 为基于上游 `main`（`70a304dcfd`）移植全部 12 补丁后的适配提交。

配合 `scripts/sglang/tunableop-MI210-gfx90a-rocm10.2-200w.csv` 与 `configs/sglang/start-sglang-p2-*.sh`（或 `eval/qwen4-quant-ab-20261208/launch-eval-ab.sh`）即可复现全部实测。
