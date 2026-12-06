# 运维

## 启动方式

参考环境用前台脚本启动，systemd 单元作为可选方式。cudagraph 启动约 5–7 分钟，`--enforce-eager` 约 3–4 分钟。

```bash
export VLLM_BIN=$HOME/vllm033/bin/vllm
export MODEL_DIR=$HOME/qwen4-w8a8-exp
# 系统 ROCm 7.2.4 已安装匹配的 rocprofiler-sdk；需要旧回退时把 $HOME/rocm10-core 放最前
export LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib64
configs/vllm-qwen4-256k.sh

# 1M 档（按需覆盖）
MAX_MODEL_LEN=1048576 MAX_NUM_BATCHED_TOKENS=8192 GPU_MEM_UTIL=0.95 \
  configs/vllm-qwen4-256k.sh

# 256K 吞吐档（KV 约 705K，失去 1M）
MAX_MODEL_LEN=262144 MAX_NUM_BATCHED_TOKENS=32768 GPU_MEM_UTIL=0.92 \
  configs/vllm-qwen4-256k.sh
```

systemd：

```bash
sudo install -m 644 configs/systemd/vllm-qwen4.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now vllm-qwen4
journalctl -u vllm-qwen4 -f
```

单元里的路径、用户和 `EnvironmentFile` 要按实际环境改。`TimeoutStartSec` 设为 1800，给模型加载和 cudagraph 留时间。

## 健康检查

```bash
curl -s http://127.0.0.1:8000/v1/models
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/metrics | head
```

`/v1/models` 应返回 `Qwen4-35B-A3B`；`/health` 返回 200。启动日志应包含：

```text
Resolved Engram configuration: EngramConfig(cpu_offload=True, ...)
GPU KV cache size: 1,046,543 tokens   # 1M 档为 1,138,573
Using TRITON Int8 MoE backend
Application startup complete
```

## GPU 和内存

```bash
rocm-smi --showmeminfo vram --showpower --showtemp
free -g
dmesg | grep -E 'amdgpu.*(reset|AER|kiq|HDP)' | tail
```

允许：

- `amdgpu_amdkfd_restore_userptr_worker ... hogged CPU`：KFD 恢复 pinned userptr 映射的调度警告，和 20.5GB host PLE、56GB 权重加载有关。

不允许：

- `amdgpu ... reset`、`AER`、`failed to flush HDP via KIQ`、`timeout waiting for kiq fence`、`GPU reset end with ret`。出现后停止服务，保存 `dmesg`、`amd-smi`、`rocm-smi` 输出，按硬件复位流程处理；不要反复重启服务。

## Profiler

系统 ROCm 7.2.4 已安装 `rocprofiler-sdk` / `rocprof-compute` / `hsa-amd-aqlprofile`，
`/opt/rocm/bin/rocprofv3` 为 7.2.4。`rocprofv3 --attach` 在该版本上会 abort；
用 application mode（覆盖 EngineCore 子进程）：

```bash
export LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib64
/opt/rocm/bin/rocprofv3 --kernel-trace -o /tmp/qwen4-app -f csv json -- \
  $HOME/vllm033/bin/python $HOME/profile_qwen4.py
```

`torch.profiler` 在 `LLM` 主进程看不到 EngineCore 子进程的 kernel，只适合做
CPU/加载阶段的粗看。

## 日志和启动阶段

启动分三段：

1. 权重加载：33 个 shard，约 3 分钟；
2. torch.compile：约 25 秒；
3. CUDA graph capture：约 1–2 分钟。

编译缓存放在 `~/.cache/vllm/torch_compile_cache/`。配置不变时，后续启动会复用缓存；改 `--max-model-len` 或模型后，缓存键会变，需要重新 compile。

## 停止和重启

```bash
# systemd
sudo systemctl stop vllm-qwen4
sudo systemctl restart vllm-qwen4

# 前台进程
kill -TERM <pid>
```

停止后确认 HBM 释放：

```bash
rocm-smi --showmeminfo vram | grep Used
```

同一时间只跑一个 GPU 推理服务。启动新服务前先停旧服务，等 HBM 归零。

## 回滚

### 回滚到 davetha vLLM（Qwen3.8-27B）

```bash
sudo systemctl stop vllm-qwen4
sudo docker start vllm-pf
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/v1/models
```

`vllm-pf` 是参考环境的容器名；不同环境按实际的容器名和启动命令改。回滚后 `:8000` 是 `qwen38-27b-w8a8`。

### 回滚到 llama.cpp Q6

按 [ADR 0001](decisions/0001-vllm-vs-llamacpp.md) 的步骤启动 GGUF 服务。Qwen4 Q6 需要支持 `qwen4exp` 的 llama.cpp（`b12969` 或更新），并带 MTP sidecar。

## 模型和 NFS

模型库放在 NFS 时，检查：

```bash
mount | grep <nfs-server>
ls <MODEL_ROOT>/Qwen4-35B-A3B/
df -h <MODEL_ROOT>
```

vLLM 会检测 NFS 并跳过自动预取；56GiB 权重按顺序读入。NFS 读速低会拉长启动时间，不影响运行时的 KV/PLE 路径。

## 变更流程

1. 记录当前服务参数和模型路径；
2. 停止服务，确认 HBM 归零；
3. 修改 overlay/config/脚本；
4. 启动并用 4K 请求做最小 smoke；
5. 再跑 256K 基准；
6. 更新 `docs/progress/` 和 `results/`；
7. 保留旧模型和旧脚本，直到新配置稳定。

## 监控建议

- `rocm-smi` 采 HBM、功耗、温度；
- `free -g` 看 host PLE 和 page cache；
- `dmesg` 检查 GPU 复位；
- vLLM 日志的 `Avg prompt throughput` 和 `GPU KV cache usage`；
- 服务启动时间、首 token 时间、decode 吞吐分开记录。

参考环境的功耗墙是 200W。温度和风扇策略没有纳入本仓库的自动监控，需要按机器实际情况补。
