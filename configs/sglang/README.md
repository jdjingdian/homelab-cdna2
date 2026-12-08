# SGLang ROCm 10.2 启动配置（MI210 ×1, 200W）

所有脚本均禁用 AITER/FlyDSL，使用 `scripts/sglang/tunableop-MI210-gfx90a-rocm10.2-200w.csv`，并引用标准模型库路径 `/mnt/qnap/llm-models/Qwen4-35B-A3B/`（复现时按本地模型库路径调整 `WORK` / `MODEL`）。

| 脚本 | 变体与模式 | 200W 实测定位 |
|---|---|---|
| `start-sglang-p2-mixed-dflash2-1m.sh` | `local-Qwen4-35B-A3B-MoE4-Dense8` + `RadixArk-Qwen4-35B-A3B-DFlash2-draft`（**1M 原生 BF16 KV**） | **单卡综合主力**：`1,188,992` BF16 KV，数学 `196` / 代码 `136` / 通用 `117–128` / 1M `94.8 tok/s`（Peak VRAM `60.44 GiB`） |
| `start-sglang-p2-w8a8-dflash2-256k.sh` | `local-Qwen4-35B-A3B-W8A8-INT8` + `RadixArk-Qwen4-35B-A3B-DFlash2-draft`（256K） | **256K 无损极速**：256K Prefill `6,991`，数学 `212`，结构化 `267–318 tok/s` |
| `start-sglang-p2-mixed-256k.sh` | `local-Qwen4-35B-A3B-MoE4-Dense8`（非投机，256K，KV `1.67M`） | **稳态非投机最高单流**：4K `119.6` / 32K `118.2` / 256K `103.9 tok/s`，零接受率波动 |
| `start-sglang-p2-w8a8-256k.sh` | `local-Qwen4-35B-A3B-W8A8-INT8`（非投机，256K） | **无损 W8A8 高并发最佳能效**：4K `105.5` / 256K `91.7–96.5`，`4K c=5` 达 `238.34 tok/s`（`153.5W`） |
