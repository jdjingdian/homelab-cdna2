# SPDX-License-Identifier: Apache-2.0
"""Tiled QSA indexer scorer (GPU prefill path).

The stock ``_qsa_mqa_paged_kernel`` runs one program per (query row, 32-column
tile), so every query row re-reads the whole compressed key cache and the four
indexer heads re-read it again.  At 256K context that makes the indexer ~50% of
prefill time.  This kernel tiles BLOCK_M query rows and uses ``tl.dot`` so one
key tile serves BLOCK_M rows and all NUM_HEADS heads.

Only valid for a single request (all rows share one page-table row); the caller
checks ``page_table.shape[0] == 1`` and falls back to the original kernel
otherwise.
"""

from __future__ import annotations

import math
import os

import torch

from vllm.triton_utils import HAS_TRITON, tl, triton


@triton.jit
def _qsa_indexer_gemm_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    token_to_req_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_cache_block,
    stride_cache_token,
    stride_cache_dim,
    stride_table_page,
    stride_logits_row,
    num_rows,
    num_columns,
    num_pages,
    score_divisor,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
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
    # Single-request path: the caller guarantees page_table has one row.
    sequence_length = tl.load(sequence_lengths_ptr)
    visible = tl.minimum(
        (query_position + 1) // COMPRESS_RATIO,
        sequence_length // COMPRESS_RATIO,
    )
    if pid_n == 0:
        tl.store(visible_blocks_ptr + rows, visible, mask=row_ok)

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

    # (BLOCK_D, BLOCK_N): one column per compressed-key vector.
    keys = tl.load(
        k_cache_ptr
        + safe_page[None, :] * stride_cache_block
        + page_offset[None, :] * stride_cache_token
        + dims[:, None] * stride_cache_dim,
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


@triton.jit
def _qsa_indexer_heads_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    token_to_req_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_cache_block,
    stride_cache_token,
    stride_cache_dim,
    stride_table_page,
    stride_logits_row,
    num_rows,
    num_columns,
    num_pages,
    score_divisor,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
) -> None:
    """Head-stacked scorer: one ``tl.dot((NUM_HEADS*BLOCK_M, D), (D, BN))``.

    The four indexer heads are packed along the dot M axis (m-major:
    stack row ``m*NUM_HEADS + h``).  The ReLU'd results are summed in head
    order (``((d0 + d1) + d2) + d3``) so the fp32 accumulation is bit-identical
    to the per-head kernel above.  Only valid for ``NUM_HEADS == 4``; the caller
    checks that and falls back otherwise.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    dims = tl.arange(0, BLOCK_D)
    row_ok = rows < num_rows

    request = tl.load(token_to_req_ptr + rows, mask=row_ok, other=-1)
    req_ok = (request >= 0)
    query_position = tl.load(query_positions_ptr + rows, mask=row_ok, other=0)
    sequence_length = tl.load(sequence_lengths_ptr)
    visible = tl.minimum(
        (query_position + 1) // COMPRESS_RATIO,
        sequence_length // COMPRESS_RATIO,
    )
    if pid_n == 0:
        tl.store(visible_blocks_ptr + rows, visible, mask=row_ok)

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
    safe_page = tl.maximum(physical_page, 0).to(tl.int64)

    # (BLOCK_D, BLOCK_N): one column per compressed-key vector, loaded once.
    keys = tl.load(
        k_cache_ptr
        + safe_page[None, :] * stride_cache_block
        + page_offset[None, :] * stride_cache_token
        + dims[:, None] * stride_cache_dim,
        mask=col_ok[None, :] & (dims[:, None] < HEAD_DIM),
        other=0.0,
    )

    # Stack the NUM_HEADS heads along M (m-major: r = m * NUM_HEADS + h).
    stack = tl.arange(0, BLOCK_M * NUM_HEADS)
    m_id = stack // NUM_HEADS
    head_id = stack % NUM_HEADS
    q_rows = pid_m * BLOCK_M + m_id
    q_ok = q_rows < num_rows
    qstack = tl.load(
        q_ptr
        + q_rows[:, None] * stride_q_row
        + head_id[:, None] * stride_q_head
        + dims[None, :] * stride_q_dim,
        mask=q_ok[:, None] & (dims[None, :] < HEAD_DIM),
        other=0.0,
    )
    stacked = tl.maximum(tl.dot(qstack, keys, out_dtype=tl.float32), 0.0)

    # (BLOCK_M*H, BN) -> (BLOCK_M, H, BN) -> (BLOCK_M, BN, H) -> sequential sum.
    x = tl.reshape(stacked, (BLOCK_M, NUM_HEADS, BLOCK_N))
    x = tl.permute(x, 0, 2, 1)
    x = tl.reshape(x, (BLOCK_M, BLOCK_N, 2, 2))
    lo, hi = tl.split(x)
    h0, h2 = tl.split(lo)
    h1, h3 = tl.split(hi)
    acc = ((h0 + h1) + h2) + h3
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


def qsa_indexer_gemm(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    num_columns: int | None = None,
    score_scale: float | None = None,
    block_m: int = 32,
    block_n: int = 128,
    num_warps: int = 4,
    heads_stacked: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop-in replacement for ``qsa_mqa_paged`` for single-request prefill.

    ``heads_stacked`` selects the head-stacked dot (one ``(4*BLOCK_M, D)`` dot
    instead of four ``(BLOCK_M, D)`` dots).  ``None`` reads
    ``VLLM_QSA_INDEXER_HEADS`` (default off).  Bit-exact with the per-head
    kernel for NUM_HEADS == 4; falls back otherwise.
    """
    if not q.is_cuda or not HAS_TRITON:
        raise RuntimeError("QSA indexer GEMM requires a GPU and Triton")
    if page_table.ndim != 2 or page_table.shape[0] != 1:
        raise ValueError("QSA indexer GEMM requires a single page-table row")
    if k_cache.ndim != 4 or k_cache.shape[2] != 1:
        raise ValueError("QSA cache must be [pages, page_size, 1, head_dim]")
    if q.dtype != torch.bfloat16 or k_cache.dtype != torch.bfloat16:
        raise ValueError("QSA indexer GEMM requires bf16 query and cache")
    if k_cache.shape[3] != q.shape[2]:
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

    capacity = page_table.shape[1] * k_cache.shape[1]
    columns = capacity if num_columns is None else int(num_columns)
    if columns < 0:
        raise ValueError("QSA score width must be non-negative")
    logits = torch.empty((q.shape[0], columns), dtype=torch.float32, device=q.device)
    visible_blocks = torch.empty(q.shape[0], dtype=torch.int32, device=q.device)
    if not q.shape[0] or not columns:
        return logits, visible_blocks

    heads_stacked = (
        os.environ.get("VLLM_QSA_INDEXER_HEADS", "0") == "1"
        if heads_stacked is None
        else bool(heads_stacked)
    )
    # The split-based head reduction is written for exactly four heads and a
    # power-of-two BLOCK_M (so 4*BLOCK_M is a valid tl.arange / dot M).
    use_heads = (
        heads_stacked
        and q.shape[1] == 4
        and block_m > 0
        and (block_m & (block_m - 1)) == 0
        and 4 * block_m >= 16
    )

    grid = (triton.cdiv(q.shape[0], block_m), triton.cdiv(columns, block_n))
    kernel = _qsa_indexer_heads_kernel if use_heads else _qsa_indexer_gemm_kernel
    kernel[grid](
        q,
        k_cache,
        page_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        visible_blocks,
        logits,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(3),
        page_table.stride(1),
        logits.stride(0),
        q.shape[0],
        columns,
        k_cache.shape[0],
        float(score_divisor),
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=page_table.shape[1],
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=triton.next_power_of_2(q.shape[2]),
        COMPRESS_RATIO=compress_ratio,
        num_warps=num_warps,
    )
    return logits, visible_blocks
