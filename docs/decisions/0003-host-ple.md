# 0003：PLE 表放在 host

- 状态：accepted
- 日期：2026-12-06

## 背景

Qwen4-35B-A3B 有约 20B 参数的 n-gram embedding（PLE），FP8 下约 20.5GB。MI210 只有 64GB HBM。GPU 权重（W8A8 experts + BF16 其余）约 36GB；256K KV 池约 21.4GiB；如果再放 20.5GB PLE，会超过 64GB。

## 选项

1. **PLE 放 GPU**：36GB 权重 + 20.5GB PLE = 56.5GB，加上 KV 和激活会 OOM；256K 不可行。
2. **PLE pinned-host**：vLLM 的 `EngramConfig(cpu_offload=True)`，表在 host pinned 内存，UVA lookup；GPU 只保留权重和 KV。
3. **PLE 磁盘 offload**：vLLM 0.33 的 `disk_offload` 只支持 CUDA 上的 Qwen4Exp，ROCm 不可用。
4. **BF16 PLE host**：41GB host 内存，62GB 机器放不下权重加载的 page cache 和运行时。

## 决定

采用选项 2：PLE 以 FP8 存在 host pinned 内存，vLLM 在 layer 2 做 UVA lookup。

## 后果

- host RAM 需要约 20.5GB pinned，加上进程和 page cache，62GB 机器可用但余量不大；
- 同一时间只能跑一个 Qwen4 实例，否则会 pin 两份 PLE；
- 启动和权重加载时 dmesg 会出现 `amdgpu_amdkfd_restore_userptr_worker ... hogged CPU`，属于预期；
- PLE 的 lookup 是每 token 的额外 host 访问，decode 性能会受 host 内存带宽和 UVA 路径影响；
- 如果要跑 1M，KV 需要约占 4 倍，host PLE 不变，HBM 仍是限制。
