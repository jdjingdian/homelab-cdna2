# SPDX-License-Identifier: Apache-2.0
"""Contiguous-K QSA indexer scorer (GPU prefill path).

The tiled scorer in ``qsa_indexer_gemm`` already reuses one K tile across
BLOCK_M rows and the four indexer heads, but it still gathers every K tile
through the paged ``k_cache`` (``page_table`` indirection).  On MI210 that
gather leaves the 512-row x ~61K-column scoring at ~14-17 TFLOPS versus ~68
TFLOPS for an identity page table, because the per-column address arithmetic
defeats wide vector loads.

This module adds:

* ``qsa_indexer_pack``: a Triton kernel that materialises the logical columns
  ``[0, columns)`` of the compressed-K cache into a contiguous
  ``(columns, head_dim)`` bf16 buffer (invalid columns zero-filled).  It is a
  pure copy of the same bf16 values, so downstream math is bit-exact.
* ``qsa_indexer_gemm_packed``: the same tiled scorer as ``qsa_indexer_gemm``
  but reading K from the packed buffer.  The ``tl.dot`` tile shape, the four
  head accumulation, the ``visible`` mask and the ``-inf`` semantics are
  unchanged.

The caller packs **once per prefill call** before the row-chunk loop; packing
inside the loop would repeat the gather for every slice.
"""

from __future__ import annotations

import math

import torch

from vllm.triton_utils import HAS_TRITON, tl, triton


@triton.jit
def _qsa_indexer_pack_kernel(
    k_cache_ptr,
    page_table_ptr,
    out_ptr,
    stride_cache_block,
    stride_cache_token,
    stride_cache_dim,
    stride_table_page,
    num_columns,
    num_pages,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    pid_n = tl.program_id(0)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    dims = tl.arange(0, BLOCK_D)

    col_ok = cols < num_columns
    logical_page = cols // PAGE_SIZE
    page_offset = cols % PAGE_SIZE
    col_ok &= logical_page < PAGE_TABLE_WIDTH
    physical_page = tl.load(
        page_table_ptr
        + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1) * stride_table_page,
        mask=col_ok,
        other=-1,
    )
    col_ok &= (physical_page >= 0) & (physical_page < num_pages)
    # Page * block stride overflows int32 for large caches; widen first.
    safe_page = tl.maximum(physical_page, 0).to(tl.int64)

    # (BLOCK_N, BLOCK_D): one compressed-key vector per row, contiguous in D.
    keys = tl.load(
        k_cache_ptr
        + safe_page[:, None] * stride_cache_block
        + page_offset[:, None] * stride_cache_token
        + dims[None, :] * stride_cache_dim,
        mask=col_ok[:, None] & (dims[None, :] < HEAD_DIM),
        other=0.0,
    )
    # Contiguous (columns, head_dim) destination.
    tl.store(
        out_ptr + cols[:, None] * HEAD_DIM + dims[None, :],
        keys,
        mask=(cols[:, None] < num_columns) & (dims[None, :] < HEAD_DIM),
    )


@triton.jit
def _qsa_indexer_gemm_packed_kernel(
    q_ptr,
    k_packed_ptr,
    token_to_req_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_k_col,
    stride_k_dim,
    stride_logits_row,
    num_rows,
    num_columns,
    score_divisor,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
) -> None:
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    dims = tl.arange(0, BLOCK_D)
    row_ok = rows < num_rows

    request = tl.load(token_to_req_ptr + rows, mask=row_ok, other=-1)
    req_ok = (request >= 0)
    query_position = tl.load(query_positions_ptr + rows, mask=row_ok, other=0)
    # Single-request path: the caller guarantees one sequence length entry.
    sequence_length = tl.load(sequence_lengths_ptr)
    visible = tl.minimum(
        (query_position + 1) // COMPRESS_RATIO,
        sequence_length // COMPRESS_RATIO,
    )
    if pid_n == 0:
        tl.store(visible_blocks_ptr + rows, visible, mask=row_ok)

    col_ok = cols < num_columns

    # Same (BLOCK_D, BLOCK_N) tile and mask as the paged kernel, so the dot
    # operand layout (and therefore the accumulation order) is unchanged.
    keys = tl.load(
        k_packed_ptr
        + cols[None, :] * stride_k_col
        + dims[:, None] * stride_k_dim,
        mask=col_ok[None, :] & (dims[:, None] < HEAD_DIM),
        other=0.0,
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for head in tl.static_range(0, NUM_HEADS):
        query = tl.load(
            q_ptr
            + rows[:, None] * stride_q_row
            + head * stride_q_head
            + dims[None, :] * stride_q_dim,
            mask=row_ok[:, None] & (dims[None, :] < HEAD_DIM),
            other=0.0,
        )
        acc += tl.maximum(tl.dot(query, keys, out_dtype=tl.float32), 0.0)
    acc = acc / score_divisor

    valid = (
        row_ok[:, None]
        & req_ok[:, None]
        & col_ok[None, :]
        & (cols[None, :] < visible[:, None])
    )
    out = tl.where(valid, acc, -float("inf"))
    tl.store(
        logits_ptr + rows[:, None] * stride_logits_row + cols[None, :],
        out,
        mask=row_ok[:, None] & (cols[None, :] < num_columns),
    )


def qsa_indexer_pack(
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    columns: int,
    block_n: int = 128,
    num_warps: int = 4,
) -> torch.Tensor:
    """Gather logical K columns ``[0, columns)`` into a contiguous buffer."""
    if not k_cache.is_cuda or not HAS_TRITON:
        raise RuntimeError("QSA indexer pack requires a GPU and Triton")
    if k_cache.ndim != 4 or k_cache.shape[2] != 1:
        raise ValueError("QSA cache must be [pages, page_size, 1, head_dim]")
    if page_table.ndim != 2 or page_table.shape[0] != 1:
        raise ValueError("QSA indexer pack requires a single page-table row")
    if k_cache.dtype != torch.bfloat16:
        raise ValueError("QSA indexer pack requires a bf16 cache")
    columns = int(columns)
    if columns < 0:
        raise ValueError("QSA score width must be non-negative")
    head_dim = k_cache.shape[3]
    out = torch.empty((columns, head_dim), dtype=torch.bfloat16, device=k_cache.device)
    if not columns:
        return out
    grid = (triton.cdiv(columns, block_n),)
    _qsa_indexer_pack_kernel[grid](
        k_cache,
        page_table,
        out,
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(3),
        page_table.stride(1),
        columns,
        k_cache.shape[0],
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=page_table.shape[1],
        HEAD_DIM=head_dim,
        BLOCK_N=block_n,
        BLOCK_D=triton.next_power_of_2(head_dim),
        num_warps=num_warps,
    )
    return out


def qsa_indexer_gemm_packed(
    q: torch.Tensor,
    k_packed: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    num_columns: int | None = None,
    score_scale: float | None = None,
    block_m: int = 32,
    block_n: int = 128,
    num_warps: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tiled QSA scorer over a contiguous ``(columns, head_dim)`` K buffer."""
    if not q.is_cuda or not HAS_TRITON:
        raise RuntimeError("QSA indexer GEMM requires a GPU and Triton")
    if k_packed.ndim != 2:
        raise ValueError("Packed QSA cache must be [columns, head_dim]")
    if q.dtype != torch.bfloat16 or k_packed.dtype != torch.bfloat16:
        raise ValueError("QSA indexer GEMM requires bf16 query and cache")
    if k_packed.shape[1] != q.shape[2]:
        raise ValueError("QSA query and cache dimensions must match")
    if token_to_req.shape != (q.shape[0],):
        raise ValueError("QSA request mapping must match query rows")
    if query_positions.shape != (q.shape[0],):
        raise ValueError("QSA query positions must match query rows")
    if sequence_lengths.numel() != 1:
        raise ValueError("QSA sequence lengths must have one entry")
    if compress_ratio <= 0:
        raise ValueError("QSA compression ratio must be positive")

    score_divisor = math.sqrt(q.shape[2]) if score_scale is None else score_scale
    if score_divisor <= 0:
        raise ValueError("QSA score scale must be positive")

    capacity = k_packed.shape[0]
    columns = capacity if num_columns is None else int(num_columns)
    if columns < 0:
        raise ValueError("QSA score width must be non-negative")
    columns = min(columns, capacity)
    logits = torch.empty((q.shape[0], columns), dtype=torch.float32, device=q.device)
    visible_blocks = torch.empty(q.shape[0], dtype=torch.int32, device=q.device)
    if not q.shape[0] or not columns:
        return logits, visible_blocks

    grid = (triton.cdiv(q.shape[0], block_m), triton.cdiv(columns, block_n))
    _qsa_indexer_gemm_packed_kernel[grid](
        q,
        k_packed,
        token_to_req,
        query_positions,
        sequence_lengths,
        visible_blocks,
        logits,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_packed.stride(0),
        k_packed.stride(1),
        logits.stride(0),
        q.shape[0],
        columns,
        float(score_divisor),
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=triton.next_power_of_2(q.shape[2]),
        COMPRESS_RATIO=compress_ratio,
        num_warps=num_warps,
    )
    return logits, visible_blocks
