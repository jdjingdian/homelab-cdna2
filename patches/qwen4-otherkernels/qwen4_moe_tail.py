# SPDX-License-Identifier: Apache-2.0
"""Bit-exact Triton replacements for MoE tail elementwise ops (Qwen4 exp #19).

1. ``triton_moe_sum``: sums the top-k slot dimension of the MoE GEMM2 output
   ``[M, top_k, K]`` into ``[M, K]`` (bf16).  It accumulates in fp32 in
   ascending k order -- the same order and precision as the C++
   ``moe_sum_vec_kernel`` -- so the output is bit-identical.

2. ``silu_and_mul_f32`` (custom op): SwiGLU ``silu(x1) * x2`` single-rounded
   from fp32, which is what the torch.compile/inductor fused kernel
   (``mul_silu_slice``) computes, but as one dedicated kernel.  Bit-identical
   to that kernel modulo libdevice exp edge cases.

Both are env-gated by their call sites so production can be flipped back.
"""

import logging
import os

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

_log = logging.getLogger("vllm.qwen4")
_moesum_logged = False
_moesum_checks = 0
_silu_logged = False


# ---------------------------------------------------------------------------
# moe_sum
# ---------------------------------------------------------------------------
@triton.jit
def _moe_sum_kernel(
    inp_ptr,
    out_ptr,
    n_rows,
    hidden,
    top_k: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rows[:, None] < n_rows) & (cols[None, :] < hidden)
    base = inp_ptr + rows[:, None] * (top_k * hidden) + cols[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in tl.static_range(top_k):
        acc += tl.load(base + k * hidden, mask=mask, other=0.0).to(tl.float32)
    tl.store(
        out_ptr + rows[:, None] * hidden + cols[None, :],
        acc.to(tl.bfloat16),
        mask=mask,
    )


def triton_moe_sum(input: torch.Tensor, output: torch.Tensor) -> None:
    """``output[m] = sum_k input[m, k]``; bf16 in/out, fp32 accumulate."""
    hidden = output.shape[-1]
    top_k = input.numel() // output.numel()
    n_rows = output.numel() // hidden
    global _moesum_logged, _moesum_checks
    block_n = min(2048, triton.next_power_of_2(hidden))
    grid = (n_rows, triton.cdiv(hidden, block_n))
    if not _moesum_logged:
        _moesum_logged = True
        _log.info(
            "Qwen4 triton moe_sum active: rows=%d hidden=%d top_k=%d",
            n_rows, hidden, top_k,
        )
    _moe_sum_kernel[grid](
        input,
        output,
        n_rows,
        hidden,
        top_k=top_k,
        BLOCK_M=1,
        BLOCK_N=block_n,
        num_warps=8,
        num_stages=1,
    )
    if _moesum_checks < 3 and os.environ.get("VLLM_QWEN4_TAIL_CHECK", "0") == "1":
        _moesum_checks += 1
        import vllm._custom_ops as _ops

        ref = torch.empty_like(output)
        _ops.moe_sum(input, ref)
        nd = int((ref != output).sum())
        _log.info(
            "MOESUM-CHECK rows=%d hidden=%d top_k=%d neq=%d",
            n_rows, hidden, top_k, nd,
        )


# ---------------------------------------------------------------------------
# silu_and_mul (single-rounded fp32, matches inductor's fused kernel)
# ---------------------------------------------------------------------------
@triton.jit
def _silu_mul_kernel(
    x_ptr,
    out_ptr,
    n_rows,
    half,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rows[:, None] < n_rows) & (cols[None, :] < half)
    base = x_ptr + rows[:, None] * (2 * half) + cols[None, :]
    x1 = tl.load(base, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(base + half, mask=mask, other=0.0).to(tl.float32)
    y = (x1 / (1.0 + libdevice.exp(-x1))) * x2
    tl.store(out_ptr + rows[:, None] * half + cols[None, :], y.to(tl.bfloat16), mask=mask)


def _silu_and_mul_impl(x: torch.Tensor) -> torch.Tensor:
    rows, n2 = x.shape
    half = n2 // 2
    out = torch.empty((rows, half), dtype=x.dtype, device=x.device)
    global _silu_logged
    _silu_mul_kernel[(triton.cdiv(rows, 4), triton.cdiv(half, 256))](
        x, out, rows, half, BLOCK_M=4, BLOCK_N=256, num_warps=4, num_stages=1
    )
    if not _silu_logged:
        _silu_logged = True
        _log.info(
            "Qwen4 fused silu_and_mul_f32 active: shape=(%d, %d) d=%d",
            rows, n2, half,
        )
    return out


@torch.library.custom_op("vllm_qwen4::silu_and_mul_f32", mutates_args=())
def silu_and_mul_f32(x: torch.Tensor) -> torch.Tensor:
    return _silu_and_mul_impl(x)


@silu_and_mul_f32.register_fake
def _(x: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], x.shape[-1] // 2))
