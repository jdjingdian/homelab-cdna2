# 复现指南

本文从一台装好 MI210 的 Ubuntu 24.04 主机开始，走到 vLLM 0.33 的 256K 服务。参考环境是一台 PCIe 直通 MI210 的 KVM 虚拟机；裸金属主机可以跳过虚拟化部分。

## 0. 参考环境

| 项 | 值 |
|---|---|
| GPU | AMD Instinct MI210，`gfx90a`，64GB HBM2e |
| 主机 | Ubuntu 24.04，kernel 6.8.0-147 |
| CPU / 内存 | 24 vCPU / 64GB（约 62GB 可用） |
| ROCm | 系统 `/opt/rocm` = 7.2.4 |
| Python | 3.12 |
| 模型存储 | 建议放 NFS 或本地大容量盘；FP8 权重约 56GiB，W8A8 产物约 56.2GiB |

MI210 的 64GB HBM 是硬性要求。Qwen4-35B-A3B 的 GPU 权重约 36–39GB，host PLE 约 20.5GB，KV 池在 0.92 利用率下约 21.4GiB。

### 宿主准备

本文不覆盖 ROCm 驱动、PCIe 直通和 PVE/vfio 的安装；这些依赖主板、BIOS 和虚拟化配置。至少要保证：

- Ubuntu 24.04，`rocminfo` 能看到 `gfx90a`；
- ROCm 7.2.4 用户态（AMD 的 `amdgpu-install` 或发行版包）；
- Python 3.12 和 `python3.12-venv`（`sudo apt install python3.12-venv`）；
- 64GB HBM 的 MI210，以及足够的 host RAM（20.5GB PLE + 运行时）；
- 模型存储至少 120GB，给 FP8 和 W8A8 两份权重。

参考环境是 KVM guest；裸金属只要能直接看到 GPU 即可。PCIe 直通和 vfio 不在本文范围。


## 1. 检查 GPU

```bash
rocminfo | grep -m1 gfx90a
rocm-smi --showproductinfo
rocm-smi --showmeminfo vram --showpower
dmesg | grep -E 'amdgpu.*(reset|AER|kiq|HDP)' | tail
```

`gfx90a` 和 64GB 显存必须出现。`dmesg` 中允许出现 `amdgpu_amdkfd_restore_userptr_worker ... hogged CPU`，这与 pinned host 内存有关；不允许 `reset`、`AER`、`KIQ/HDP timeout`。仓库的 `scripts/check-gpu.sh` 按这个规则检查。

## 2. 安装 vLLM 0.33 ROCm 7.2 运行时

参考环境使用 vLLM 的 ROCm 7.2 nightly：

- vLLM `0.33.0rc1.dev229+g3966924d5.rocm72`
- 提交 `3966924d566340e971a6da313e790d05492aa505`
- 索引 `https://wheels.vllm.ai/rocm/nightly/rocm72/`

创建 venv 并安装：

```bash
python3 -m venv ~/vllm033
~/vllm033/bin/pip install --upgrade pip
~/vllm033/bin/pip install \
  vllm==0.33.0rc1.dev229+g3966924d5.rocm72 \
  --extra-index-url https://wheels.vllm.ai/rocm/nightly/rocm72/
```

如果目标机器不能访问 PyPI 或 vLLM 索引，可以在有网络的机器上下载完整 wheelhouse，再离线安装：

```bash
python3 -m pip download --dest wheelhouse \
  --platform manylinux_2_39_x86_64 \
  --platform manylinux_2_34_x86_64 \
  --platform manylinux_2_28_x86_64 \
  --platform manylinux_2_17_x86_64 \
  --platform manylinux2014_x86_64 \
  --python-version 3.12 --implementation cp --abi cp312 --abi abi3 --abi none \
  --only-binary=:all: \
  --extra-index-url https://wheels.vllm.ai/rocm/nightly/rocm72/ \
  "vllm==0.33.0rc1.dev229+g3966924d5.rocm72"
```

参考环境的 wheelhouse 有 220 个 wheel，约 3.6GB。`tilelang` 依赖的 `torch-c-dlpack-ext` 在 cp312 下没有可用 wheel，所以在线安装 `vllm==...` 也可能在解析阶段失败。参考环境用离线 wheelhouse + `--no-deps`：

```bash
~/vllm033/bin/pip install --no-index --no-deps wheelhouse/*.whl
```

vLLM 的 Qwen4 路径不经过 `tilelang`，缺少这个包不影响本次推理。安装后验证：

```bash
~/vllm033/bin/python -c "import vllm; print(vllm.__version__)"
```

期望输出 `0.33.0rc1.dev229+g3966924d5`。

## 3. `librocprofiler-sdk.so.1` 与 profiler 工具链

参考环境的 ROCm 7.2.4 用户态缺少 `librocprofiler-sdk.so.1`。直接 `import torch` 会报：

```text
ImportError: librocprofiler-sdk.so.1: cannot open shared object file
```

如果只建一个空 stub，会出现 `undefined symbol: rocprofiler_start_context`；HIP 运行时还会因为 `rocprofiler_set_api_table` 缺失而退出。干净的做法是安装与 ROCm 7.2.4 匹配的 `rocprofiler-sdk`（或完整的 ROCm 用户态包）。

参考环境现在用匹配的 ROCm 7.2.4 profiler 包，不再复制跨版本库：

```bash
# /etc/apt/sources.list.d/rocm.list:
# deb [arch=amd64 signed-by=...] https://repo.radeon.com/rocm/apt/7.2.4 noble main
sudo apt install rocprofiler-sdk rocprof-compute hsa-amd-aqlprofile
export LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib64
~/vllm033/bin/python -c "import torch; print(torch.__version__, torch.version.hip)"
```

如果目标机器无法安装匹配的包，可以从 davetha 的 vLLM 容器复制 TheRock ROCm 10
core libs 作为回退（参考环境早期做法；跨版本组合，不是 AMD 验证组合）：

```bash
sudo docker cp vllm-pf:/opt/python/lib/python3.14/site-packages/_rocm_sdk_core/lib \
  ~/rocm10-core
cd ~/rocm10-core
ln -sf librocprofiler-sdk.so.1 librocprofiler-sdk.so
export LD_LIBRARY_PATH=$HOME/rocm10-core:/opt/rocm/lib:/opt/rocm/lib64
```

系统包和参考容器二选一；系统包优先。

这套组合（ROCm 7.2.4 系统 + ROCm 10 core libs + torch 2.13 for ROCm 7.2）在 MI210 上完成了 matmul 和整模型推理。它不是 AMD 验证组合；如果目标机器能安装匹配的 `rocprofiler-sdk`，优先用系统包，不要复制跨版本库。

## 4. 下载官方 FP8 checkpoint

模型：ModelScope `Qwen/Qwen4-35B-A3B-FP8`，Apache-2.0。

- 架构：`Qwen4MoeForConditionalGeneration`
- 量化：`fp8`，128×128 block
- 文件：33 个 safetensors + tokenizer/config，共 56.04GiB
- 官方设计：只量化 routed experts（含 MTP experts）；attention、GDN、PLE proj、hyper-connection、shared expert、router 保持 BF16；PLE 表为 FP8，默认 pinned-host

`modelscope` CLI 可以用 `pip install modelscope` 安装。参考下载用的是 master；权重文件共享 revision `54a98b12d7a5dd39a08a18ef059aa1589dad445c`，config/tokenizer 有更晚的 per-file revision（manifest 的 `source.note` 和 `model-source.md` 有记录）。下载后按 manifest 的 SHA 校验；如果固定 revision 导致小文件不一致，以 manifest 的 SHA 为准。

```bash
export MODEL_ROOT=/path/to/models
modelscope download \
  --model Qwen/Qwen4-35B-A3B-FP8 \
  --local_dir "$MODEL_ROOT/Qwen4-35B-A3B/Qwen-Qwen4-35B-A3B-FP8"
```

下载后用 `models/manifests/Qwen-Qwen4-35B-A3B-FP8.manifest.toml` 里的文件大小和 SHA256 校验。模型权重不随仓库分发。

## 5. 转 W8A8 INT8（可选但推荐）

转换脚本只改 routed experts：FP8 block dequant → per-output-channel int8；PLE 保持 FP8；其余模块原样复制。单 expert 的相对误差约 1.1%。

```bash
~/vllm033/bin/python scripts/convert_qwen4_fp8_to_w8a8.py \
  --src "$MODEL_ROOT/Qwen4-35B-A3B/Qwen-Qwen4-35B-A3B-FP8" \
  --dst "$MODEL_ROOT/Qwen4-35B-A3B/local-Qwen4-35B-A3B-W8A8-INT8"
```

转换脚本需要 torch 和 safetensors；用 vLLM venv 的 Python，或 davetha 容器里的 `/opt/python/bin/python3`。它不需要 GPU。

转换会写 `config.json`（compressed-tensors int-quantized，targets 仅 `mlp.experts.*`）、`model.safetensors.index.json` 和 `conversion-report.json`。产物约 56.2GiB（60.3GB）。校验方法见 [models.md](models.md)。

## 6. 准备 vLLM overlay

vLLM 0.33 只注册 `Qwen4Exp*`，官方 checkpoint 的架构是 `Qwen4MoeForConditionalGeneration`。overlay 做三件事：

1. 把 config 的 `architectures`、`model_type`、`text_config.model_type`、`vision_config.model_type` 改到 `Qwen4Exp*`；
2. 给 `tokenizer_config.json` 补 `vocab_file: "tiktoken.model"`（官方 ModelScope 包缺这个键，根目录有 `tiktoken.model`）；
3. 用 symlink 组织其余文件，避免复制 56GiB 权重。

```bash
scripts/prepare-qwen4-overlay.sh \
  "$MODEL_ROOT/Qwen4-35B-A3B/local-Qwen4-35B-A3B-W8A8-INT8" \
  "$HOME/qwen4-w8a8-exp"
```

overlay 目录只包含指向权重的 symlink、改写后的 `config.json` 和 `tokenizer_config.json`。它不属于模型库，放在服务账号的 home 下即可。

## 7. 启动 256K 服务

```bash
export VLLM_BIN=$HOME/vllm033/bin/vllm
export MODEL_DIR=$HOME/qwen4-w8a8-exp
export PORT=8000
export MAX_MODEL_LEN=262144
export MAX_NUM_SEQS=1
export GPU_MEM_UTIL=0.92
export LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib64   # 回退时才加 $HOME/rocm10-core
configs/vllm-qwen4-256k.sh
```

关键参数：

| 参数 | 值 | 原因 |
|---|---|---|
| `--language-model-only` | 开启 | 跳过 vision encoder，纯文本 |
| `--max-model-len` | 262144 | 256K 上下文 |
| `--max-num-seqs` | 1 | 限制每个序列的 GDN/mamba state 显存 |
| `--max-num-batched-tokens` | 8192（256K 快档 32768） | chunked prefill 的 chunk 大小；32768 提升 prefill 但压缩 KV 池 |
| `--gpu-memory-utilization` | 0.92 | 参考环境的 KV 池为 21.4GiB |
| `--chat-template` | `tokenizer-compat/chat_template.jinja` | 参考 tokenizer 没有默认 chat template |
| cudagraph | 默认开启 | `--enforce-eager` 会降到约 8.6 tok/s |

启动分三阶段：加载 33 个 shard（约 3 分钟）、torch.compile（约 25 秒）、CUDA graph capture（约 1–2 分钟）。总时间约 5–7 分钟。日志出现 `Application startup complete` 后服务可用。

systemd 方式见 `configs/systemd/vllm-qwen4.service`，安装步骤见 `configs/systemd/README.md`。单元文件里的 `MODEL_DIR`、`VLLM_BIN` 和依赖路径按实际环境修改。

## 8. 验证

```bash
curl -s http://127.0.0.1:8000/v1/models
curl -s http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","prompt":"The capital of France is","max_tokens":16,"temperature":0}'
```

期望：

- `/v1/models` 返回 `Qwen4-35B-A3B`；
- completion 返回连贯文本；
- 日志中有 `Resolved Engram configuration: ... cpu_offload=True`、`GPU KV cache size: 1,046,543 tokens`、`Using TRITON Int8 MoE backend`。

256K 基准：

```bash
~/vllm033/bin/python scripts/bench_openai_longctx.py \
  --base-url http://127.0.0.1:8000 \
  --model Qwen4-35B-A3B \
  --tokenizer "$HOME/qwen4-w8a8-exp" \
  --prompt-tokens 260000 \
  --max-tokens 16 \
  --nonce "$(date +%s)"
```

`--nonce` 用来避免前缀缓存命中。参考结果见 [performance.md](performance.md)。

## 9. 回滚

如果机器上保留了 davetha 的 Qwen3.8-27B vLLM 容器：

```bash
sudo systemctl stop vllm-qwen4      # 或停止前台进程
sudo docker start vllm-pf
curl -s http://127.0.0.1:8000/health
```

如果走 llama.cpp Q6 回退，见 [ADR 0001](decisions/0001-vllm-vs-llamacpp.md)。

## 复现检查表

| 检查 | 期望 |
|---|---|
| `rocminfo` | `gfx90a` |
| torch | `2.13.0+git733fca1`，能完成 GPU matmul |
| vLLM import | `0.33.0rc1.dev229+g3966924d5` |
| 模型加载 | `Model loading took ~36 GiB` |
| PLE | `cpu_offload=True`，`pinned=True` |
| KV 池 | `1,046,543 tokens`（0.92 利用率、256K 配置） |
| 8K chat | 连贯输出 |
| 256K warm prefill | 约 2,500 tok/s |
| 256K warm decode | 约 80 tok/s（16 token 短测） |

如果任何一项不符，先看 [troubleshooting.md](troubleshooting.md)。
