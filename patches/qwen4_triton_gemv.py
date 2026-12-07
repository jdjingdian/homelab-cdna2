# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Qwen4 experiment
"""Triton M=1 GEMV for Qwen4 decode (env-gated).

The vLLM ROCm unquantized GEMM dispatch sends every decode (n==1) bf16 linear
to ``ops.wvSplitK``. For the shapes below a Triton GEMV is faster inside the
decode CUDA graph. A config is kept only if (a) it is faster than wvSplitK and
(b) its bf16 output stays within 1 ulp of ``wvSplitK`` over a 500-seed sweep
(random normal weights/activations, the same max-ULP metric as
``verify_triton_gemv.py``).

Only used when ``VLLM_QWEN4_TRITON_GEMV`` is not "0" (default on) and the call
is n==1, bf16, contiguous weight, no bias. Prefill (n>1) is untouched.

Shapes kept on wvSplitK (500-seed check):
  12288x2048 GDN in_proj_qkvz / 9216x2048 QSA qkv / 248320x2048 lm_head /
  1024x2048 se gate_up  -> never within 1 ulp;
  2048x4096 GDN out / QSA o, 8192x256 HC up -> no config within 1 ulp
      (least-worst 2 ulp, rare near-zero cancellation outputs);
  272x8192 HC down, 640x2048 indexer qk -> configs within 1 ulp exist but are
      slower (<=0.87x) or at parity (1.00x) vs wvSplitK.
"""

import os

import torch
import triton
import triton.language as tl

# (N, K) -> (BLOCK_N, BLOCK_K, num_warps, ulp_marker)
# ulp_marker: 0 == bit-exact vs wvSplitK over 500 seeds, 1 == <=1 bf16 ulp.
_DECODE_GEMV_CONFIGS = {
    (64, 2048): (1, 512, 1, 1),       # GDN in_proj_ba
    (256, 2048): (1, 2048, 4, 1),     # MoE router
    (2048, 512): (1, 512, 1, 1),      # shared-expert down
}

_LOGGED = False


def decode_gemv_enabled() -> bool:
    return os.environ.get("VLLM_QWEN4_TRITON_GEMV", "1") != "0"


@triton.jit
def _gemv_m1_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_N,), tl.float32)
    for k0 in tl.range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        x = tl.load(x_ptr + offs_k, mask_k, other=0.0)
        w = tl.load(
            w_ptr + offs_n[:, None] * K + offs_k[None, :],
            mask_n[:, None] & mask_k[None, :],
            other=0.0,
        )
        acc += tl.sum(w.to(tl.float32) * x.to(tl.float32)[None, :], axis=1)
    tl.store(y_ptr + offs_n, acc.to(tl.bfloat16), mask_n)


def maybe_decode_gemv(x: torch.Tensor, weight: torch.Tensor):
    """Return the GEMV output for a tabulated n==1 shape, else None."""
    global _LOGGED
    if x.dim() != 2 or x.shape[0] != 1:
        return None
    N, K = weight.shape
    cfg = _DECODE_GEMV_CONFIGS.get((N, K))
    if cfg is None:
        return None
    BLOCK_N, BLOCK_K, warps = cfg[0], cfg[1], cfg[2]
    out = x.new_empty((*x.shape[:-1], N))
    xv = x.reshape(-1, x.size(-1))
    if not xv.is_contiguous():
        xv = xv.contiguous()
    _gemv_m1_kernel[(triton.cdiv(N, BLOCK_N),)](
        xv,
        weight,
        out.view(-1),
        N,
        K,
        BLOCK_N,
        BLOCK_K,
        num_warps=warps,
    )
    if not _LOGGED:
        _LOGGED = True
        import logging

        logging.getLogger(__name__).info(
            "Qwen4 Triton decode GEMV active: %d shapes, env=%s",
            len(_DECODE_GEMV_CONFIGS),
            os.environ.get("VLLM_QWEN4_TRITON_GEMV"),
        )
    return out
