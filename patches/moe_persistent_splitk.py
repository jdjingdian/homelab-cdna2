#!/usr/bin/env python3
"""Qwen4 MoE int8 experiments (2026-12-07, experiment #13).

Prototype Triton kernels for the *int8 W8A8 per-channel, dynamic per-token*
MoE grouped GEMM used by vLLM 0.33 on MI210 (E=256, N=1024/K=2048 w13,
N=2048/K=512 w2, topk=8):

  * moe_int8_persistent_kernel : identical math to fused_moe_kernel, but a
    persistent tile loop (`for tile in range(pid, num_tiles, num_programs)`)
    instead of a one-tile-per-program grid.  Bit-identical output.
  * moe_int8_splitk_kernel     : K split across grid axis 1, int32 partials.
  * moe_int8_splitk_reduce_kernel : int32 sum of the K splits, then the same
    dequant epilogue as fused_moe_kernel.

NOTE on "int32 accumulation is exact": the *production* kernel initialises its
accumulator as float32 and does `accumulator += tl.dot(a, b)` per BK step, i.e.
each int8 dot result (int32, <= BK*127*127 = 2.06e6 for BK=128) is converted to
fp32 (exact, < 2**24) and added in fp32.  After the 8th step the running sum can
exceed 2**24, so the production accumulation is *not* the exact int32 sum.
Split-K therefore cannot be bit-equal to the production kernel; it is expected
to differ by <= 1 fp32 ulp (usually 0 bf16 ulp after the final cast).

This module is a *patch / experiment* copy, not wired into the vLLM service.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.fused_moe import (
    _prepare_expert_assignment,
    try_get_optimal_moe_config,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.activation import (
    MoEActivation,
    apply_moe_activation,
)
from vllm.model_executor.layers.fused_moe.utils import moe_kernel_quantize_input


@triton.jit
def _tile_common(
    a_ptr,
    b_ptr,
    c_ptr,
    a_scale_ptr,
    b_scale_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded,
    N,
    K,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_asm,
    stride_bse,
    stride_bsn,
    pid_m,
    pid_n,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    top_k: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token_id = pid_m * BLOCK_SIZE_M + offs
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts == -1:
        # EP-only path; never taken on a single GPU (expert_map is None).
        zero = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32).to(
            c_ptr.dtype.element_ty
        )
        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        c_ptrs = (
            c_ptr
            + stride_cm * offs_token[:, None]
            + stride_cn * offs_cn[None, :]
        )
        c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
        tl.store(c_ptrs, zero, mask=c_mask)
        return

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (
        offs_token[:, None] // top_k * stride_am + offs_k[None, :] * stride_ak
    )
    b_ptrs = (
        b_ptr
        + off_experts * stride_be
        + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
    )
    # per-channel weight scale, per-token activation scale
    b_scale_ptrs = b_scale_ptr + off_experts * stride_bse + offs_bn[None, :] * stride_bsn
    b_scale = tl.load(b_scale_ptrs)
    a_scale_ptrs = a_scale_ptr + (offs_token // top_k) * stride_asm
    a_scale = tl.load(a_scale_ptrs, mask=token_mask, other=0.0)[:, None]

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(
            a_ptrs,
            mask=token_mask[:, None] & (offs_k[None, :] < K - k * BLOCK_SIZE_K),
            other=0.0,
        )
        b = tl.load(
            b_ptrs,
            mask=offs_k[:, None] < K - k * BLOCK_SIZE_K,
            other=0.0,
        )
        accumulator += tl.dot(a, b)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    accumulator = accumulator * a_scale * b_scale
    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0)
        accumulator *= moe_weight[:, None]
    accumulator = accumulator.to(c_ptr.dtype.element_ty)

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)


@triton.jit
def moe_int8_persistent_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    a_scale_ptr,
    b_scale_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N,
    K,
    EM,
    num_valid_tokens,
    num_tiles,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_asm,
    stride_bse,
    stride_bsn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    top_k: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_progs = tl.num_programs(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    n_iters = tl.cdiv(num_tiles, num_progs)
    for it in range(0, n_iters):
        tile = pid + it * num_progs
        group_id = tile // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = tl.maximum(
            tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M), 1
        )
        pid_m = first_pid_m + ((tile % num_pid_in_group) % group_size_m)
        pid_n = (tile % num_pid_in_group) // group_size_m
        if (tile < num_tiles) & (pid_m * BLOCK_SIZE_M < num_tokens_post_padded):
            _tile_common(
                a_ptr, b_ptr, c_ptr, a_scale_ptr, b_scale_ptr, topk_weights_ptr,
                sorted_token_ids_ptr, expert_ids_ptr, num_tokens_post_padded,
                N, K, num_valid_tokens,
                stride_am, stride_ak, stride_be, stride_bk, stride_bn,
                stride_cm, stride_cn, stride_asm, stride_bse, stride_bsn,
                pid_m, pid_n,
                BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K,
                top_k, MUL_ROUTED_WEIGHT,
            )


@triton.jit
def moe_int8_splitk_kernel(
    a_ptr,
    b_ptr,
    partial_ptr,  # int32 [num_tiles, BLOCK_SIZE_M, BLOCK_SIZE_N]
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N,
    K,
    EM,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    top_k: tl.constexpr,
    SPLIT_K: tl.constexpr,
    USE_INT32_ACC: tl.constexpr,
):
    tile = tl.program_id(axis=0)
    pid_k = tl.program_id(axis=1)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    total_tiles = num_pid_m * num_pid_n
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = tile // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((tile % num_pid_in_group) % group_size_m)
    pid_n = (tile % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    acc_dtype = tl.int32 if USE_INT32_ACC else tl.float32
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=acc_dtype)
    if pid_m * BLOCK_SIZE_M < num_tokens_post_padded:
        offs = tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
        offs_token_id = pid_m * BLOCK_SIZE_M + offs
        offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
        token_mask = offs_token < num_valid_tokens
        off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
        if off_experts != -1:
            offs_bn = (
                pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)
            ) % N
            offs_k = tl.arange(0, BLOCK_SIZE_K)
            k_per_split = tl.cdiv(K, SPLIT_K)
            k_lo = pid_k * k_per_split
            k_hi = tl.minimum(k_lo + k_per_split, K)
            a_ptrs = (
                a_ptr
                + offs_token[:, None] // top_k * stride_am
                + (k_lo + offs_k[None, :]) * stride_ak
            )
            b_ptrs = (
                b_ptr
                + off_experts * stride_be
                + ((k_lo + offs_k[:, None]) * stride_bk + offs_bn[None, :] * stride_bn)
            )
            for k in range(k_lo, k_hi, BLOCK_SIZE_K):
                a = tl.load(
                    a_ptrs,
                    mask=token_mask[:, None]
                    & (offs_k[None, :] < k_hi - k),
                    other=0.0,
                )
                b = tl.load(
                    b_ptrs,
                    mask=offs_k[:, None] < k_hi - k,
                    other=0.0,
                )
                accumulator += tl.dot(a, b)
                a_ptrs += BLOCK_SIZE_K * stride_ak
                b_ptrs += BLOCK_SIZE_K * stride_bk
                if USE_INT32_ACC:
                    accumulator = accumulator.to(tl.int32)
    p = partial_ptr + (
        pid_k.to(tl.int64) * total_tiles + tile.to(tl.int64)
    ) * (BLOCK_SIZE_M * BLOCK_SIZE_N)
    offs_m = tl.arange(0, BLOCK_SIZE_M)
    offs_n = tl.arange(0, BLOCK_SIZE_N)
    tl.store(
        p + offs_m[:, None] * BLOCK_SIZE_N + offs_n[None, :],
        accumulator,
    )


@triton.jit
def moe_int8_splitk_reduce_kernel(
    partial_ptr,   # int32 [num_tiles, BM, BN]
    a_ptr,
    c_ptr,
    a_scale_ptr,
    b_scale_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N,
    K,
    EM,
    num_valid_tokens,
    stride_am,
    stride_cm,
    stride_cn,
    stride_asm,
    stride_bse,
    stride_bsn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    top_k: tl.constexpr,
    SPLIT_K: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
):
    tile = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = tile // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((tile % num_pid_in_group) % group_size_m)
    pid_n = (tile % num_pid_in_group) // group_size_m
    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return
    offs = tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + pid_m * BLOCK_SIZE_M + offs).to(tl.int64)
    token_mask = offs_token < num_valid_tokens
    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    offs_m = tl.arange(0, BLOCK_SIZE_M)
    offs_n = tl.arange(0, BLOCK_SIZE_N)
    base = tile.to(tl.int64) * (BLOCK_SIZE_M * BLOCK_SIZE_N)
    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.int32)
    for s in range(0, SPLIT_K):
        acc += tl.load(
            partial_ptr + base + s * (num_pid_m * num_pid_n * BLOCK_SIZE_M * BLOCK_SIZE_N)
            + offs_m[:, None] * BLOCK_SIZE_N + offs_n[None, :]
        )
    if off_experts == -1:
        return
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    out = acc.to(tl.float32)
    b_scale = tl.load(
        b_scale_ptr + off_experts * stride_bse + offs_bn[None, :] * stride_bsn
    )
    a_scale_ptrs = a_scale_ptr + (offs_token // top_k) * stride_asm
    a_scale = tl.load(a_scale_ptrs, mask=token_mask, other=0.0)[:, None]
    out = out * a_scale * b_scale
    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0)
        out *= moe_weight[:, None]
    out = out.to(c_ptr.dtype.element_ty)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, out, mask=c_mask)


# ---------------------------------------------------------------------------
# Launcher: mirrors vLLM's TritonExperts.apply for the int8 per-channel path.
# ---------------------------------------------------------------------------
DEFAULT_CFG = dict(
    BLOCK_SIZE_M=64,
    BLOCK_SIZE_N=128,
    BLOCK_SIZE_K=128,
    GROUP_SIZE_M=1,
    num_warps=8,
    num_stages=2,
    waves_per_eu=0,
    matrix_instr_nonkdim=16,
    kpack=2,
)


def _launch_one(
    A,
    B,
    C,
    A_scale,
    B_scale,
    topk_weights,
    sorted_token_ids,
    expert_ids,
    num_tokens_post_padded,
    top_k,
    mul_routed_weight,
    cfg,
    mode,
    split_k,
    num_programs,
    partial=None,
):
    N = B.size(1)
    K = B.size(2)
    EM = sorted_token_ids.size(0)
    num_tokens = A.size(0) * top_k if top_k > 1 else A.size(0)
    BM = cfg["BLOCK_SIZE_M"]
    BN = cfg["BLOCK_SIZE_N"]
    BK = cfg["BLOCK_SIZE_K"]
    num_tiles = triton.cdiv(EM, BM) * triton.cdiv(N, BN)
    meta = dict(
        BLOCK_SIZE_M=BM,
        BLOCK_SIZE_N=BN,
        BLOCK_SIZE_K=BK,
        GROUP_SIZE_M=cfg["GROUP_SIZE_M"],
        top_k=top_k,
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
        waves_per_eu=cfg.get("waves_per_eu", 0),
        matrix_instr_nonkdim=cfg.get("matrix_instr_nonkdim", 16),
        kpack=cfg.get("kpack", 2),
    )
    common = (
        N,
        K,
        EM,
        num_tokens,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(2),
        B.stride(1),
        C.stride(1),
        C.stride(2),
        A_scale.stride(0),
        B_scale.stride(0),
        B_scale.stride(1),
    )
    if mode == "persistent":
        grid = (min(num_tiles, num_programs),)
        moe_int8_persistent_kernel[grid](
            A, B, C, A_scale, B_scale, topk_weights,
            sorted_token_ids, expert_ids, num_tokens_post_padded,
            N, K, EM, num_tokens, num_tiles, *common[4:],
            MUL_ROUTED_WEIGHT=mul_routed_weight, **meta,
        )
    elif mode == "splitk":
        grid = (num_tiles, split_k)
        moe_int8_splitk_kernel[grid](
            A, B, partial,
            sorted_token_ids, expert_ids, num_tokens_post_padded,
            N, K, EM, num_tokens, *common[4:9],
            SPLIT_K=split_k, USE_INT32_ACC=True, **meta,
        )
        moe_int8_splitk_reduce_kernel[(num_tiles,)](
            partial, A, C, A_scale, B_scale, topk_weights,
            sorted_token_ids, expert_ids, num_tokens_post_padded,
            N, K, EM, num_tokens,
            A.stride(0), C.stride(1), C.stride(2),
            A_scale.stride(0), B_scale.stride(0), B_scale.stride(1),
            BLOCK_SIZE_M=BM, BLOCK_SIZE_N=BN, GROUP_SIZE_M=cfg["GROUP_SIZE_M"],
            top_k=top_k, SPLIT_K=split_k, MUL_ROUTED_WEIGHT=mul_routed_weight,
            num_warps=cfg["num_warps"], num_stages=2,
        )
    else:
        raise ValueError(mode)


def fused_experts_proto(
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    w1_scale,
    w2_scale,
    mode="persistent",
    split_k=2,
    cfg=None,
    ctas_per_cu=1,
    partials=None,
):
    """int8 W8A8, per-channel weights, dynamic per-token activations, SiLU."""
    cfg = dict(DEFAULT_CFG if cfg is None else cfg)
    M = hidden_states.shape[0]
    top_k = topk_ids.shape[1]
    E, N, K = w1.size()

    a1q, a1s = moe_kernel_quantize_input(
        hidden_states, None, torch.int8, per_act_token_quant=True, block_shape=None
    )
    sorted_ids, expert_ids, npp = moe_align_block_size(
        topk_ids.to(torch.int32), cfg["BLOCK_SIZE_M"], E, None
    )
    cache13 = torch.empty(
        M * top_k * max(N, K), device=hidden_states.device, dtype=hidden_states.dtype
    )
    c1 = cache13[: M * top_k * N].view(M, top_k, N)
    c3 = cache13[: M * top_k * K].view(M, top_k, K)
    c2 = torch.empty((M * top_k, N // 2), device=hidden_states.device,
                     dtype=hidden_states.dtype)
    out = torch.empty_like(hidden_states)

    BM = cfg["BLOCK_SIZE_M"]
    BN = cfg["BLOCK_SIZE_N"]
    nt_w1 = triton.cdiv(sorted_ids.size(0), BM) * triton.cdiv(N, BN)
    # w2: N2 = w2.size(1), K2 = w2.size(2)
    nt_w2 = triton.cdiv(sorted_ids.size(0), BM) * triton.cdiv(w2.size(1), BN)
    num_programs = 104 * ctas_per_cu

    if mode == "splitk" and partials is None:
        n = max(nt_w1, nt_w2) * BM * BN
        partials = torch.empty(split_k * n, dtype=torch.int32,
                               device=hidden_states.device)
    p_w1 = None if partials is None else partials[: split_k * nt_w1 * BM * BN]
    p_w2 = None if partials is None else partials[: split_k * nt_w2 * BM * BN]

    _launch_one(a1q, w1, c1, a1s, w1_scale, topk_weights, sorted_ids, expert_ids,
                npp, top_k, False, cfg, mode, split_k, num_programs, p_w1)

    apply_moe_activation(MoEActivation.SILU, c2, c1.view(-1, N))
    a2q, a2s = moe_kernel_quantize_input(
        c2, None, torch.int8, per_act_token_quant=True, block_shape=None
    )
    _launch_one(a2q, w2, c3, a2s, w2_scale, topk_weights, sorted_ids, expert_ids,
                npp, 1, True, cfg, mode, split_k, num_programs, p_w2)
    ops.moe_sum(c3, out)
    return out
