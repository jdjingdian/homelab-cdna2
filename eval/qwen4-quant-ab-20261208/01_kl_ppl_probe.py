#!/usr/bin/env python3
"""Distribution-level quantization probe: PPL, Forward KL, Top-1/Top-5 agreement.

Uses SGLang native /generate with return_logprob=True, logprob_start_len=0,
top_logprobs_num=20 across a fixed 4-domain corpus (code, zh_tech, en_tech,
structured_math_json) so W8A8 vs MoE4-Dense8 are compared token-for-token.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import requests


def build_corpus() -> List[Dict[str, str]]:
    """Deterministic multi-domain evaluation texts (~10K-14K tokens total)."""
    # 1. Python / Systems / GPU Kernel Code (most sensitive to INT4 weight noise)
    code_1 = '''import math
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, Generic, List, Optional, Tuple, TypeVar

K = TypeVar("K")
V = TypeVar("V")


@dataclass
class CacheMetrics:
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    bytes_stored: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0


class ShardedByteBudgetLRU(Generic[K, V]):
    """Thread-safe byte-bounded LRU cache with atomic prefix pinning."""

    def __init__(self, max_bytes: int, num_shards: int = 16) -> None:
        if max_bytes <= 0 or num_shards <= 0:
            raise ValueError("max_bytes and num_shards must be positive")
        self._num_shards = num_shards
        per_shard = max(1, max_bytes // num_shards)
        self._shards = [_LRUShard(per_shard) for _ in range(num_shards)]

    def _shard_for(self, key: K) -> "_LRUShard":
        return self._shards[hash(key) % self._num_shards]

    def get(self, key: K) -> Optional[V]:
        return self._shard_for(key).get(key)

    def put(self, key: K, value: V, nbytes: int, pinned: bool = False) -> bool:
        return self._shard_for(key).put(key, value, nbytes, pinned=pinned)

    def unpin(self, key: K) -> None:
        self._shard_for(key).unpin(key)


class _LRUShard:
    def __init__(self, budget: int) -> None:
        self._budget = budget
        self._lock = threading.Lock()
        self._entries: OrderedDict = OrderedDict()
        self._sizes: Dict = {}
        self._pins: Dict = {}
        self._used = 0
        self.metrics = CacheMetrics()

    def get(self, key):
        with self._lock:
            if key not in self._entries:
                self.metrics.misses += 1
                return None
            self._entries.move_to_end(key)
            self.metrics.hits += 1
            return self._entries[key]

    def put(self, key, value, nbytes: int, pinned: bool = False) -> bool:
        if nbytes > self._budget:
            return False
        with self._lock:
            if key in self._entries:
                self._used -= self._sizes[key]
                self._entries.move_to_end(key)
            while self._used + nbytes > self._budget:
                victim = None
                for candidate in self._entries:
                    if self._pins.get(candidate, 0) == 0 and candidate != key:
                        victim = candidate
                        break
                if victim is None:
                    return False
                del self._entries[victim]
                self._used -= self._sizes.pop(victim)
                self._pins.pop(victim, None)
                self.metrics.evictions += 1
            self._entries[key] = value
            self._sizes[key] = nbytes
            self._used += nbytes
            if pinned:
                self._pins[key] = self._pins.get(key, 0) + 1
            self.metrics.bytes_stored = self._used
            return True

    def unpin(self, key) -> None:
        with self._lock:
            if key in self._pins and self._pins[key] > 0:
                self._pins[key] -= 1
'''

    code_2 = '''// CDNA2 (gfx90a) SWAR INT4 group-128 dequantization and dot product kernel
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <stdint.h>

__device__ __forceinline__ int32_t sdot4_i8(uint32_t a, uint32_t b, int32_t acc) {
    return __builtin_amdgcn_sdot4(a, b, acc, false);
}

__device__ __forceinline__ uint32_t unpack_low_nibbles_signed(uint32_t packed) {
    // Extract 4 low nibbles (bits 0..3, 8..11, 16..19, 24..27), subtract zero-point 8
    uint32_t lo = packed & 0x0F0F0F0Fu;
    return lo ^ 0x08080808u; // maps [0..15] -> signed offset when combined carefully
}

extern "C" __global__ void gemv_int4_g128_swar(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ w_packed,
    const uint16_t* __restrict__ w_scales_bf16,
    hip_bfloat16* __restrict__ out,
    int N,
    int K
) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    const int lane = threadIdx.x; // 0..63 in wave64
    const int groups = K >> 7;    // group_size = 128
    float acc = 0.0f;

    for (int g = lane; g < groups; g += 64) {
        int32_t g_dot = 0;
        const uint32_t* w_ptr = w_packed + ((size_t)row * (K >> 3)) + (g << 4);
        const uint32_t* x_ptr = reinterpret_cast<const uint32_t*>(x_i8 + (g << 7));
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            uint32_t wp = w_ptr[i];
            uint32_t xv0 = x_ptr[i * 2 + 0];
            uint32_t xv1 = x_ptr[i * 2 + 1];
            uint32_t b0 = (((wp >> 0) & 0xFu) - 8u) & 0xFFu;
            uint32_t b1 = (((wp >> 4) & 0xFu) - 8u) & 0xFFu;
            uint32_t b2 = (((wp >> 8) & 0xFu) - 8u) & 0xFFu;
            uint32_t b3 = (((wp >> 12) & 0xFu) - 8u) & 0xFFu;
            uint32_t w0 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            g_dot = sdot4_i8(w0, xv0, g_dot);
            uint32_t b4 = (((wp >> 16) & 0xFu) - 8u) & 0xFFu;
            uint32_t b5 = (((wp >> 20) & 0xFu) - 8u) & 0xFFu;
            uint32_t b6 = (((wp >> 24) & 0xFu) - 8u) & 0xFFu;
            uint32_t b7 = (((wp >> 28) & 0xFu) - 8u) & 0xFFu;
            uint32_t w1 = b4 | (b5 << 8) | (b6 << 16) | (b7 << 24);
            g_dot = sdot4_i8(w1, xv1, g_dot);
        }
        uint32_t raw_bf16 = w_scales_bf16[(size_t)row * groups + g];
        float ws = __uint_as_float(raw_bf16 << 16);
        acc += static_cast<float>(g_dot) * ws * x_scales[g];
    }

    // Wave64 butterfly reduction
    for (int offset = 32; offset > 0; offset >>= 1) {
        acc += __shfl_down(acc, offset, 64);
    }
    if (lane == 0) {
        out[row] = hip_bfloat16(acc);
    }
}
'''

    # 2. Chinese Technical & Engineering Architecture Prose
    zh_tech_1 = """在大规模混合专家模型（Mixture-of-Experts, MoE）的推理部署中，显存带宽、计算吞吐与量化精度之间存在极为精细的权衡。以 35B 总参数、3B 激活参数的稀疏混合专家架构为例，当模型同时融合线性注意力（Gated DeltaNet, GDN）与分组稀疏全注意力（Qwen Sparse Attention, QSA）时，系统瓶颈会在不同阶段发生显著迁移。

在短上下文与中长上下文的逐词解码（Decode）阶段，单请求每次前向传播仅处理 1 个 token（或引入投机解码后处理 4 到 8 个校验 token）。此时算术强度极低，性能几乎完全受限于 HBM 高带宽内存的权重读取速度。若采用全量 W8A8 INT8 量化，256 个路由专家与共享密集层合计占据约 36.7 GiB 显存，单次解码需从 HBM 搬运约 3.1 GiB 权重；而当路由专家进一步压缩至分组 128 对称 INT4（W4A16/W4A8）、密集投影与注意力保持 INT8 时，模型常驻显存骤降至 20.8 GiB，单步激活权重读取量削减近半。不仅显存带宽压力大幅缓解，释放出的近 16 GiB HBM 还可以直接转化为原生 BF16 KV 缓存容量，使单张 64 GiB 加速卡原生承载超过 100 万 token 的上下文窗口。

然而，工程实践反复证明，路由专家 4-bit 量化并非毫无代价。首先，在长上下文预填充（Prefill）阶段，计算转变为算力受限（Compute-Bound），硬件矩阵核心（如 CDNA2 的 INT8/BF16 MFMA 指令）无法直接消费 4-bit 整数权重，必须在片上或临时缓冲区中完成 INT4 到 INT8/BF16 的反量化与重排，这引入了额外的指令开销与寄存器压力。其次，从数值分布的角度看，MoE 路由门控（Router Gate）和专家输出之间存在非线性放大效应：即便单层权重误差在均方误差意义下很小，但在代码语法生成、严格格式指令遵循、长链多步符号数学推理以及函数调用 JSON 参数构造等对局部 token 概率极其敏感的场景下，Top-1 与 Top-2 候选词之间哪怕微小的 logit 翻转，都可能沿着自回归链条不断累积，最终导致单元测试失败或工具调用解析异常。

因此，在确定生产推理路线之前，不能仅凭单一的困惑度（Perplexity）或趋近饱和的简单算术题分数下结论，而必须构建覆盖分布级 KL 散度、代码执行通过率、严格指令遵循、硬核数学推理、中文专业知识、超长上下文多针聚合以及真实代理工具调用的多维对照实验，并通过逐题配对的 McNemar 精确统计检验来判定差异究竟源于系统性精度退化还是随机采样波动。"""

    zh_tech_2 = """分布式存储与分级 KV 缓存架构设计中，三层或四层介质之间的带宽落差决定了调度策略的有效性。以单卡 64 GiB HBM2e（约 1.6 TB/s）、主机 96 GiB DDR4/DDR5 内存（PCIe Gen4 x16 实测有效带宽约 24–28 GB/s）、本地 NVMe 固态盘（约 3–7 GB/s）以及基于 10GbE RDMA/iSER 的远端存储池（上限约 1.15 GB/s）为例，每一层的延迟与吞吐都相差一个数量级。

对于常规多头注意力或分组查询注意力，每个 token 的 KV 占用往往高达数百 KB，因此单请求 256K 上下文会消耗数十 GB 空间，冷恢复耗时动辄数十秒。但当模型采用 3:1 的线性注意力与全注意力混合架构时，仅占 1/4 层数的全注意力层需要保留 token 级 KV 缓存，单 token 原生 BF16 KV 成本压缩至 20 KiB（每 256K 上下文仅约 5.0 GiB）。在此基础上，96 GiB 主机内存即可在 L2 层热缓存超过 12 份完整的 256K 会话上下文，且通过 PCIe DMA 换入单份 256K 上下文仅需约 0.2 秒——远快于重算预填充所需的 35 到 40 秒。

进一步地，当系统引入本地 NVMe 作为 L3 温缓存、10G iSER 块设备作为 L4 冷归档时，应当采用异步回写（Write-Behind）与两阶段预取机制，避免慢速远端块存储直接阻塞 GPU 推理流水线。在多用户并发场景下，若两个 700K 超长上下文请求交替活跃，L1 HBM 与 L2 主机内存之间的页级交换配合前缀基数树（Radix Tree）去重，可以在不触发全量重算的前提下平滑维持高并发承载能力。"""

    # 3. English Technical / Systems / ML Prose
    en_tech_1 = """Speculative decoding with block-diffusion draft models fundamentally reshapes the latency-throughput Pareto frontier of autoregressive Transformer inference. Unlike traditional single-token tree drafters such as Eagle or Medusa that generate candidate continuations sequentially across K draft steps, a parallel block-diffusion drafter such as DFlash2 predicts a full block of B=8 masked tokens in a single forward pass conditioned on multi-layer target hidden states and a lightweight draft KV cache.

During verification, the target model processes all B tokens in parallel as a micro-prefill batch of size M=B per active request. On architectures with ample matrix-core FLOPs relative to memory bandwidth—such as AMD Instinct MI210 (CDNA2, gfx90a) at a 200W thermal envelope—verifying 8 tokens concurrently amortizes the HBM weight traffic of every MoE and dense projection across 8 positions at nearly the same wall-clock cost as decoding 1 or 2 tokens. When the mean accepted length reaches 4.5 to 6.5 tokens per block on structured code or mathematical derivations, effective generation speed scales by 1.8x to 2.8x without altering the target model's output distribution under lossless rejection sampling.

However, achieving this speedup on ROCm requires eliminating hidden host and kernel launch bottlenecks that dominate small-batch execution. Every uncaptured eager kernel launch adds 8 to 15 microseconds of CPU dispatch overhead; multiplied across 40 hybrid layers and 5 draft layers, eager execution can burn more than 6 milliseconds per step before a single arithmetic instruction retires. Capturing both the target verification pass and the draft diffusion pass inside HIP Graphs, replacing atomic spin-barriers in hyper-connection mixing with deterministic two-pass Triton reductions, and fusing grouped dynamic convolutions with residual RMSNorm are all essential prerequisites for unlocking the theoretical hardware speedup."""

    en_tech_2 = """Evaluating post-training quantization schemes for Mixture-of-Experts models requires careful separation between representational distortion and downstream task sensitivity. Weight-only 4-bit group quantization with group size 128 reduces the dynamic range mismatch within each 128-element slice by storing a per-group FP16 or BF16 scale factor, yet quantization noise still interacts non-uniformly with outlier activation channels. In gated SwiGLU feed-forward blocks, small perturbations to the SiLU gate projection can shift activations across the high-curvature region near zero, amplifying relative errors after elementwise multiplication with the up projection.

To measure this degradation rigorously without confounding variables, both candidate checkpoints must be served under identical decoding hyperparameters (temperature 0.0, identical random seed, identical chat template and reasoning parser, and identical context window). Collecting per-item binary verdicts across diverse domains enables exact McNemar paired hypothesis testing: given n_10 items solved only by the baseline W8A8 model and n_01 items solved only by the compressed MoE4-Dense8 model, the two-sided exact binomial p-value quantifies whether net accuracy differences exceed random tie-breaking noise. Pairing this statistical rigor with token-level KL divergence on fixed corpora and live agentic tool-calling trials yields a complete, decision-ready assessment."""

    # 4. Structured JSON, Tool-Calling Transcript & Symbolic Math Derivation
    struct_math = '''{"schema_version": "2.1", "task": "k8s_rollout_reconcile", "constraints": {"max_unavailable": 1, "min_ready_seconds": 30, "canary_weight_pct": 15, "rollback_on_p99_ms_gt": 250.0}, "tools": [{"name": "kubectl_get_pods", "arguments": {"namespace": "inference-prod", "label_selector": "app=sglang-qwen4,tier=gpu", "output": "json"}}, {"name": "prometheus_query_range", "arguments": {"query": "histogram_quantile(0.99, sum(rate(sglang_e2e_request_latency_seconds_bucket[5m])) by (le, revision))", "start": "2026-12-08T12:00:00Z", "end": "2026-12-08T13:00:00Z", "step": "30s"}}, {"name": "patch_traffic_split", "arguments": {"service": "qwen4-gateway", "weights": {"rev-w8a8": 85, "rev-moe4": 15}, "dry_run": false}}]}

Theorem (Discrete Convexity of Quantization Error under Group Scaling):
Let w in R^K be partitioned into G = K / g contiguous groups w^{(1)}, ..., w^{(G)} of size g = 128.
For symmetric b-bit integer quantization with q_max = 2^{b-1} - 1 (so q_max = 7 for INT4 and 127 for INT8),
the optimal minmax scale for group j is s_j = ||w^{(j)}||_inf / q_max, and the quantized weight is
w_hat^{(j)} = s_j * clip(round(w^{(j)} / s_j), -q_max, q_max).

Suppose an input activation vector x in R^K has componentwise second moment E[x_i^2] = sigma_i^2.
Under the high-resolution uniform quantization noise model e_i ~ Uniform(-s_j / 2, s_j / 2) independent across i,
the expected squared output error for a single output channel y = w^T x satisfies:
  E[(w^T x - w_hat^T x)^2] = sum_{j=1}^{G} (s_j^2 / 12) * sum_{i in group j} sigma_i^2.

Comparing b = 8 (per-channel, G = 1, q_max = 127) against b = 4 (group-128, G = K/128, q_max = 7):
The ratio of error variances is bounded by:
  R = (127 / 7)^2 * [ sum_j ||w^{(j)}||_inf^2 * Sigma_j ] / [ ||w||_inf^2 * sum_j Sigma_j ]
    ≈ 329.16 * rho_outlier,
where rho_outlier in (0, 1] measures how localized weight outliers are across groups.
Even when rho_outlier = 0.05 (strong localization of weight outliers), INT4-G128 incurs ~16x higher squared
weight quantization variance than per-channel INT8, which explains why sensitive layers (attention projections,
shared expert, dense projections, and lm_head) benefit disproportionately from remaining at INT8 or BF16 while
routed MoE experts (which are sparser and averaged across top-8 weighted paths) tolerate INT4 far more gracefully.
'''

    return [
        {"id": "code_py_lru", "domain": "code", "text": code_1},
        {"id": "code_hip_swar", "domain": "code", "text": code_2},
        {"id": "zh_tech_moe", "domain": "zh_tech", "text": zh_tech_1},
        {"id": "zh_tech_cache", "domain": "zh_tech", "text": zh_tech_2},
        {"id": "en_tech_dflash", "domain": "en_tech", "text": en_tech_1},
        {"id": "en_tech_quant", "domain": "en_tech", "text": en_tech_2},
        {"id": "struct_json_math", "domain": "structured_math", "text": struct_math},
    ]


def collect_logprobs(base_url: str, out_path: Path, top_k: int = 20) -> None:
    corpus = build_corpus()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    url = base_url.rstrip("/") + "/generate"
    records = []
    t0 = time.time()
    for item in corpus:
        payload = {
            "text": item["text"],
            "sampling_params": {
                "max_new_tokens": 1,
                "temperature": 0.0,
            },
            "return_logprob": True,
            "logprob_start_len": 0,
            "top_logprobs_num": top_k,
        }
        resp = requests.post(url, json=payload, timeout=180)
        resp.raise_for_status()
        data = resp.json()
        meta = data["meta_info"]
        input_lps = meta["input_token_logprobs"]  # list of [logprob, token_id, text?]
        input_tops = meta["input_top_logprobs"]   # list of None or list of [logprob, token_id, text?]
        tokens = []
        for idx, lp_entry in enumerate(input_lps):
            lp = lp_entry[0]
            tid = lp_entry[1]
            if lp is None:
                continue
            top_list = input_tops[idx] if idx < len(input_tops) and input_tops[idx] is not None else []
            top_dict = {str(t[1]): float(t[0]) for t in top_list if t is not None and t[0] is not None}
            tokens.append({"pos": idx, "token_id": int(tid), "logprob": float(lp), "top": top_dict})
        nll = -float(np.mean([t["logprob"] for t in tokens]))
        ppl = math.exp(nll)
        print(f"  [{item['id']}] domain={item['domain']} tokens={len(tokens)} ppl={ppl:.4f}")
        records.append({
            "id": item["id"],
            "domain": item["domain"],
            "num_tokens": len(tokens),
            "ppl": ppl,
            "tokens": tokens,
        })
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(records)} items ({sum(r['num_tokens'] for r in records)} tokens) to {out_path} in {time.time()-t0:.1f}s")


def _compute_pair_kl(top_p: Dict[str, float], top_q: Dict[str, float]) -> Tuple[float, float]:
    """Compute forward KL(P||Q) over union of top-K logprobs with safe tail floor."""
    keys = set(top_p.keys()) | set(top_q.keys())
    if not keys:
        return 0.0, 0.0
    p_vals = np.array([math.exp(top_p[k]) if k in top_p else 1e-9 for k in keys], dtype=np.float64)
    q_vals = np.array([math.exp(top_q[k]) if k in top_q else 1e-9 for k in keys], dtype=np.float64)
    # Add residual probability mass bucket if < 1
    p_rem = max(1e-9, 1.0 - float(np.sum([math.exp(v) for v in top_p.values()])))
    q_rem = max(1e-9, 1.0 - float(np.sum([math.exp(v) for v in top_q.values()])))
    p = np.append(p_vals, p_rem)
    q = np.append(q_vals, q_rem)
    p /= p.sum()
    q /= q.sum()
    kl_pq = float(np.sum(p * np.log(p / q)))
    m = 0.5 * (p + q)
    jsd = float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))
    return kl_pq, jsd


def compare_logprobs(path_a: Path, path_b: Path, out_json: Path, name_a: str, name_b: str) -> None:
    recs_a = {r["id"]: r for r in (json.loads(line) for line in path_a.open())}
    recs_b = {r["id"]: r for r in (json.loads(line) for line in path_b.open())}

    by_domain: Dict[str, Dict[str, List[float]]] = {}
    all_nll_a, all_nll_b, all_kl, all_jsd, all_abs_dlp = [], [], [], [], []
    all_top1, all_top5 = [], []

    for rid, ra in recs_a.items():
        rb = recs_b[rid]
        dom = ra["domain"]
        d = by_domain.setdefault(dom, {"nll_a": [], "nll_b": [], "kl": [], "jsd": [], "abs_dlp": [], "top1": [], "top5": []})
        ta_list, tb_list = ra["tokens"], rb["tokens"]
        assert len(ta_list) == len(tb_list), f"Token count mismatch in {rid}: {len(ta_list)} vs {len(tb_list)}"
        for ta, tb in zip(ta_list, tb_list):
            assert ta["token_id"] == tb["token_id"], f"Token ID mismatch in {rid} pos {ta['pos']}"
            nll_a = -ta["logprob"]
            nll_b = -tb["logprob"]
            abs_dlp = abs(ta["logprob"] - tb["logprob"])
            kl, jsd = _compute_pair_kl(ta["top"], tb["top"])
            top_a_sorted = sorted(ta["top"].items(), key=lambda kv: kv[1], reverse=True)
            top_b_sorted = sorted(tb["top"].items(), key=lambda kv: kv[1], reverse=True)
            t1 = 1.0 if (top_a_sorted and top_b_sorted and top_a_sorted[0][0] == top_b_sorted[0][0]) else 0.0
            a5 = {k for k, _ in top_a_sorted[:5]}
            b5 = {k for k, _ in top_b_sorted[:5]}
            t5 = 1.0 if (top_a_sorted and top_a_sorted[0][0] in b5) else 0.0
            for bucket, val in [("nll_a", nll_a), ("nll_b", nll_b), ("kl", kl), ("jsd", jsd), ("abs_dlp", abs_dlp), ("top1", t1), ("top5", t5)]:
                d[bucket].append(val)
            all_nll_a.append(nll_a)
            all_nll_b.append(nll_b)
            all_kl.append(kl)
            all_jsd.append(jsd)
            all_abs_dlp.append(abs_dlp)
            all_top1.append(t1)
            all_top5.append(t5)

    def summarize(nll_a, nll_b, kl, jsd, abs_dlp, top1, top5):
        ppl_a = math.exp(float(np.mean(nll_a)))
        ppl_b = math.exp(float(np.mean(nll_b)))
        return {
            "num_tokens": len(nll_a),
            f"ppl_{name_a}": round(ppl_a, 4),
            f"ppl_{name_b}": round(ppl_b, 4),
            "ppl_delta": round(ppl_b - ppl_a, 4),
            "ppl_rel_pct": round((ppl_b - ppl_a) / ppl_a * 100.0, 3),
            "kl_mean": round(float(np.mean(kl)), 5),
            "kl_median": round(float(np.median(kl)), 5),
            "kl_p95": round(float(np.percentile(kl, 95)), 5),
            "kl_p99": round(float(np.percentile(kl, 99)), 5),
            "jsd_mean": round(float(np.mean(jsd)), 5),
            "abs_dlogp_mean": round(float(np.mean(abs_dlp)), 5),
            "abs_dlogp_gt_0.5_pct": round(float(np.mean(np.array(abs_dlp) > 0.5)) * 100.0, 3),
            "top1_agree_pct": round(float(np.mean(top1)) * 100.0, 2),
            "top1_in_top5_pct": round(float(np.mean(top5)) * 100.0, 2),
        }

    report = {
        "name_a": name_a,
        "name_b": name_b,
        "overall": summarize(all_nll_a, all_nll_b, all_kl, all_jsd, all_abs_dlp, all_top1, all_top5),
        "by_domain": {
            dom: summarize(d["nll_a"], d["nll_b"], d["kl"], d["jsd"], d["abs_dlp"], d["top1"], d["top5"])
            for dom, d in by_domain.items()
        },
    }
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pc = sub.add_parser("collect")
    pc.add_argument("--base-url", default="http://127.0.0.1:30000")
    pc.add_argument("--out", required=True)
    pc.add_argument("--top-k", type=int, default=20)

    pm = sub.add_parser("compare")
    pm.add_argument("--a", required=True)
    pm.add_argument("--b", required=True)
    pm.add_argument("--name-a", default="w8a8")
    pm.add_argument("--name-b", default="moe4_dense8")
    pm.add_argument("--out", required=True)

    args = p.parse_args()
    if args.cmd == "collect":
        collect_logprobs(args.base_url, Path(args.out), args.top_k)
    else:
        compare_logprobs(Path(args.a), Path(args.b), Path(args.out), args.name_a, args.name_b)


if __name__ == "__main__":
    main()
